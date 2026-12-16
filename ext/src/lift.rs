//! Batched lifting of many maps through one target complex, one bidegree at a time.
use std::{
    any::Any,
    future::Future,
    ops::Range,
    pin::Pin,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    task::{Context, Poll, Waker},
};

use algebra::module::Module;
use fp::vector::FpVector;
use once::OnceVec;
use sseq::coordinates::Bidegree;

use crate::{chain_complex::ChainComplex, utils::parallel};

/// Where a lift step gets its quasi-inverse solves from; see [`Lifter::lift`].
///
/// A step is an `async` function that awaits [`Lifter::lift`] at the point where it needs vectors
/// lifted. What happens there depends on who runs the step:
///
/// - A single-map caller passes [`Lifter::immediate`], which solves on the spot, and runs the step
///   with [`run_now`].
/// - [`MultiLift`] gives each step of a bidegree a lifter that parks the step instead, so it can
///   gather the vectors of every step before solving them together, and then resumes the steps.
pub struct Lifter<'a>(Mode<'a>);

/// The two behaviours of a [`Lifter`].
enum Mode<'a> {
    /// Solve against this target as soon as a lift is requested.
    Immediate(&'a dyn Solve),
    /// Park the step with its request in the slot until [`MultiLift`] has solved it.
    Batched(Mutex<Slot>),
}

/// What a parked step and [`MultiLift`] hand each other through a batched [`Lifter`].
#[derive(Default)]
enum Slot {
    /// The step is not waiting for a lift.
    #[default]
    Idle,
    /// The step is parked until these vectors are lifted at `b`.
    Requested { b: Bidegree, inputs: Vec<FpVector> },
    /// The lifts of the requested vectors, for the step to pick up when it is next polled.
    Solved(Vec<FpVector>),
}

impl<'a> Lifter<'a> {
    /// A lifter that solves each request against `target` as soon as it is made, so that a step
    /// using it never parks.
    pub fn immediate<CC: ChainComplex>(target: &'a CC) -> Self {
        Self(Mode::Immediate(target))
    }

    /// A lifter that parks its step at each request, for [`MultiLift`] to solve.
    fn batched() -> Self {
        Self(Mode::Batched(Mutex::new(Slot::Idle)))
    }

    /// Lift `inputs` through the quasi-inverse of the target at bidegree `b`; the `i`th result
    /// lifts `inputs[i]`.
    ///
    /// # Errors
    ///
    /// If the target cannot lift at `b`; see [`LiftError`].
    pub async fn lift(
        &self,
        b: Bidegree,
        inputs: Vec<FpVector>,
    ) -> Result<Vec<FpVector>, LiftError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        match &self.0 {
            Mode::Immediate(target) => target.solve(b, &inputs),
            Mode::Batched(slot) => {
                *slot.lock().unwrap() = Slot::Requested { b, inputs };
                // No waker is involved: `MultiLift` polls the step again once it has filled the
                // slot.
                let results = std::future::poll_fn(|_| {
                    let mut slot = slot.lock().unwrap();
                    match std::mem::take(&mut *slot) {
                        Slot::Solved(results) => Poll::Ready(results),
                        waiting => {
                            *slot = waiting;
                            Poll::Pending
                        }
                    }
                })
                .await;
                Ok(results)
            }
        }
    }

    /// The request a parked step is waiting on.
    fn take_request(&self) -> (Bidegree, Vec<FpVector>) {
        let Mode::Batched(slot) = &self.0 else {
            unreachable!("only a batched lifter parks its step");
        };
        match std::mem::take(&mut *slot.lock().unwrap()) {
            Slot::Requested { b, inputs } => (b, inputs),
            _ => panic!("a step parked on something other than `Lifter::lift`"),
        }
    }

    /// Hand a parked step the lifts of its request.
    fn fulfil(&self, results: Vec<FpVector>) {
        let Mode::Batched(slot) = &self.0 else {
            unreachable!("only a batched lifter parks its step");
        };
        *slot.lock().unwrap() = Slot::Solved(results);
    }
}

/// [`ChainComplex::apply_quasi_inverse`] without the type parameters, so that a [`Lifter`] need not
/// name its target's type.
trait Solve: Sync {
    /// Lift `inputs` through the quasi-inverse at `b`, or fail if it is unavailable.
    fn solve(&self, b: Bidegree, inputs: &[FpVector]) -> Result<Vec<FpVector>, LiftError>;
}

impl<CC: ChainComplex> Solve for CC {
    fn solve(&self, b: Bidegree, inputs: &[FpVector]) -> Result<Vec<FpVector>, LiftError> {
        let dim = self.module(b.s()).dimension(b.t());
        let mut results = vec![FpVector::new(self.prime(), dim); inputs.len()];
        if self.apply_quasi_inverse(&mut results, b, inputs) {
            Ok(results)
        } else {
            Err(LiftError { b })
        }
    }
}

/// Run a step that was given a [`Lifter::immediate`] to completion.
///
/// # Panics
///
/// If the step parks, which only a step driven by [`MultiLift`] does.
pub fn run_now<T>(step: impl Future<Output = T>) -> T {
    match poll(std::pin::pin!(step)) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("a step run with `run_now` must use an immediate `Lifter`"),
    }
}

/// Poll `step` without a waker to notify; see [`Lifter::lift`].
fn poll<T>(step: Pin<&mut (impl Future<Output = T> + ?Sized)>) -> Poll<T> {
    step.poll(&mut Context::from_waker(Waker::noop()))
}

/// A step of a [`Liftable`], run by polling it; see [`Liftable::step`].
pub type LiftStep<'a> = Pin<Box<dyn Future<Output = anyhow::Result<()>> + Send + 'a>>;

/// Something built by a sequence of quasi-inverse solves against a common target complex, one
/// target bidegree at a time.
///
/// Implemented by chain-map extension
/// ([`MuResolutionHomomorphism`](crate::resolution_homomorphism::MuResolutionHomomorphism)), the
/// chain-homotopy lifts of the Massey machinery
/// ([`ChainHomotopy`](crate::chain_complex::ChainHomotopy)), and the secondary lifts (via
/// [`batch_extend_secondary`](crate::secondary::batch_extend_secondary)). They all lift through the
/// *same* target quasi-inverse at a given bidegree, so [`MultiLift`] can gather a batch across
/// implementors of different kinds and solve it once.
///
/// The interface is deliberately free of the target/source type parameters: a step is a boxed
/// future that asks its [`Lifter`] for lifts of plain vectors, so the driver never needs to name a
/// liftable's internal state.
pub trait Liftable: Sync + Send {
    /// The step of this liftable whose quasi-inverse solve is at target bidegree `b`.
    ///
    /// Returns `None` if this liftable has nothing to do at `b` because it is out of range.
    /// Otherwise the step does its work when polled, awaiting `lifter` for the lifts it needs at
    /// `b`; a step that turns out to need none (already computed, an augmentation step,
    /// zero-dimensional) completes without asking. A step fails only on inputs that do not lift.
    fn step<'a>(&'a self, b: Bidegree, lifter: &'a Lifter<'a>) -> Option<LiftStep<'a>>;

    /// Whether this lifts through `target`, so [`MultiLift::new`] can check that every participant
    /// shares one. Implementors compare it against their own target by identity, not by value: two
    /// equal-looking complexes have unrelated quasi-inverse stores.
    fn lifts_through(&self, target: &dyn Any) -> bool;
}

/// A [`MultiLift`] sweep stopped because the shared target could not lift at a bidegree.
///
/// [`ChainComplex::apply_quasi_inverse`] returns `false` when the quasi-inverse it needs is not
/// available, e.g. a save directory that is missing quasi-inverses. The sweep then stops scheduling
/// new bidegrees, lets the ones already running finish, and reports the first failure here.
///
/// The liftables keep the outputs of every cell that finished, including cells past the failed
/// bidegree, which a step's "already computed" check does not see. Sweeping them again would
/// register those outputs twice and panic, so discard the liftables and rebuild them instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiftError {
    /// The output (target) bidegree at which the quasi-inverse was unavailable.
    pub b: Bidegree,
}

impl std::fmt::Display for LiftError {
    /// Name the bidegree the target could not lift at.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "failed to lift at target bidegree (n, s) = ({}, {}): the target's quasi-inverse is \
             unavailable there",
            self.b.n(),
            self.b.s()
        )
    }
}

impl std::error::Error for LiftError {}

/// Extends several [`Liftable`]s that share one target complex, together, in bidegree-major order.
///
/// At each output bidegree the inputs of every participating liftable are gathered and lifted with
/// a single [`ChainComplex::apply_quasi_inverse`], so the target's quasi-inverse there is solved
/// once and shared across all of them rather than recomputed once per liftable.
///
/// Each output bidegree is a rayon task, started once the bidegrees it depends on are done, and its
/// liftables run up to their lift in parallel. This follows the resolution's own scheduler: every fan-out
/// inside a bidegree is a `ParallelGuard`ed region, and a bidegree task that starts on a thread
/// waiting inside one (i.e. stolen by it) hands itself back to be spawned again instead of running
/// there. Otherwise a cheap bidegree's fan-out could wait
/// for a whole unrelated, expensive bidegree that one of its threads stole.
///
/// Single-map callers do not need this — one map hits each bidegree once, so it already recomputes
/// each quasi-inverse once. Those should use
/// [`MuResolutionHomomorphism`](crate::resolution_homomorphism::MuResolutionHomomorphism)`::extend_all`.
pub struct MultiLift<CC> {
    target: Arc<CC>,
    liftables: Vec<Arc<dyn Liftable>>,
}

impl<CC: ChainComplex + Sync> MultiLift<CC> {
    /// Build a driver over `liftables`.
    ///
    /// # Panics
    ///
    /// If any liftable lifts through a complex other than `target`. Batching them would solve their
    /// steps against the wrong quasi-inverse, silently producing invalid lifts.
    pub fn new(target: Arc<CC>, liftables: Vec<Arc<dyn Liftable>>) -> Self
    where
        CC: 'static,
    {
        for liftable in &liftables {
            assert!(
                liftable.lifts_through(&*target),
                "every liftable in a MultiLift must lift through the same target complex"
            );
        }
        Self { target, liftables }
    }

    /// Extend every liftable as far as the shared target is resolved, batching the quasi-inverse
    /// solve at each output bidegree.
    ///
    /// # Errors
    ///
    /// If the target cannot lift at some bidegree; see [`LiftError`].
    pub fn extend_all(&self) -> Result<(), LiftError> {
        self.extend_bounded(None)
    }

    /// Like [`extend_all`](Self::extend_all), but sweeping only the *output* bidegrees `(s, t)`
    /// with `s <= bound.s()` and `n <= bound.n()`. Use this when the batch's results are read only
    /// up to a known bidegree.
    ///
    /// Note the coordinates: `bound` is in the shared target's bidegrees, whereas the single-map
    /// [`MuResolutionHomomorphism`](crate::resolution_homomorphism::MuResolutionHomomorphism)`::extend_through_stem`
    /// bounds the map's *source*. A liftable of shift `d` swept to output `bound` is therefore
    /// defined up to source `bound + d`.
    ///
    /// # Errors
    ///
    /// If the target cannot lift at some bidegree; see [`LiftError`].
    pub fn extend_through_stem(&self, bound: Bidegree) -> Result<(), LiftError> {
        self.extend_bounded(Some(bound))
    }

    /// Shared driver for [`extend_all`](Self::extend_all) and
    /// [`extend_through_stem`](Self::extend_through_stem). `bound`, when present, caps the swept
    /// output bidegrees to its stem profile (intersected with the target's computed range).
    fn extend_bounded(&self, bound: Option<Bidegree>) -> Result<(), LiftError> {
        if self.liftables.is_empty() {
            return Ok(());
        }
        let mut max_s = self.target.next_homological_degree();
        if let Some(bound) = bound {
            max_s = std::cmp::min(max_s, bound.s() + 1);
        }
        if max_s <= 0 {
            return Ok(());
        }

        // Per-output-row completion frontier, so a finished cell can tell which cells of the next
        // row it unblocks. Cell (s, t) is recorded at index `t - min_t` of row `s`.
        let completion: OnceVec<OnceVec<()>> = OnceVec::new();
        for _ in 0..max_s {
            completion.push(OnceVec::new());
        }

        let sweep = Sweep {
            lift: self,
            completion,
            min_t: self.target.min_degree(),
            max_s,
            bound,
            failure: Failure::default(),
            span: tracing::Span::current(),
        };
        sweep.run();
        sweep.failure.into_result()
    }

    /// Process one output bidegree: run every participating liftable's step up to its lift, do one
    /// batched lift for all of them, then let each finish. Returns the newly-contiguous frontier of
    /// this output row.
    ///
    /// If the batched lift fails, or another cell has already failed, the cell records the failure
    /// and returns an empty frontier, so nothing that depends on it is scheduled and the sweep
    /// drains instead of waiting on a cell that will never finish.
    fn step_cell(
        &self,
        b: Bidegree,
        completion: &OnceVec<OnceVec<()>>,
        min_t: i32,
        failure: &Failure,
    ) -> Range<i32> {
        if failure.is_set() {
            return b.t()..b.t();
        }

        /// The outcome of polling a step: a step fails only on inputs that do not lift, which is a
        /// caller error rather than a missing quasi-inverse.
        fn is_done(polled: Poll<anyhow::Result<()>>) -> bool {
            match polled {
                Poll::Ready(result) => {
                    result.unwrap_or_else(|e| panic!("{e:#}"));
                    true
                }
                Poll::Pending => false,
            }
        }

        let lifters: Vec<Lifter> = std::iter::repeat_with(Lifter::batched)
            .take(self.liftables.len())
            .collect();

        // Each step reads only shared data and writes only its own liftable, so the steps are
        // independent; collecting them in order keeps the batch deterministic.
        let mut parked: Vec<(&Lifter, LiftStep<'_>)> =
            parallel::guarded_map(self.liftables.len(), |i| {
                let lifter = &lifters[i];
                let mut step = self.liftables[i].step(b, lifter)?;
                (!is_done(poll(step.as_mut()))).then_some((lifter, step))
            })
            .into_iter()
            .flatten()
            .collect();

        // A step usually lifts once, so this runs once; a step that lifts again joins the next
        // batch.
        while !parked.is_empty() {
            let mut inputs: Vec<FpVector> = Vec::new();
            let mut counts: Vec<usize> = Vec::with_capacity(parked.len());
            for (lifter, _) in &parked {
                let (at, mut request) = lifter.take_request();
                assert_eq!(
                    at, b,
                    "a step in a MultiLift cell must lift at the cell's bidegree"
                );
                counts.push(request.len());
                inputs.append(&mut request);
            }

            let mut results = match self.target.solve(b, &inputs) {
                Ok(results) => results.into_iter(),
                Err(error) => {
                    // Drop the parked steps unresumed: nothing they would record is valid.
                    failure.set(error);
                    return b.t()..b.t();
                }
            };
            for ((lifter, _), count) in parked.iter().zip(counts) {
                lifter.fulfil(results.by_ref().take(count).collect());
            }
            parked.retain_mut(|(_, step)| !is_done(poll(step.as_mut())));
        }

        // `completion` tracks the contiguous frontier of finished degrees per output row (s-value).
        // `push_ooo()` marks position `(b.t() - min_t)` as done and returns the range of positions
        // that this made newly contiguous from 0 (empty if a gap remains below). Convert from
        // relative (0-indexed, relative to min_t) to absolute coordinates.
        let frontier = completion[b.s() as usize].push_ooo((), (b.t() - min_t) as usize);
        (frontier.start as i32 + min_t)..(frontier.end as i32 + min_t)
    }
}

/// One [`MultiLift`] sweep over the output plane, with every cell a rayon task.
///
/// Cell `(s, t)` depends on cells `(s - 1, t')` for all `t' < t` (a lift at `(s, t)` reads the
/// liftables' values one row down, in lower degrees). So the cells of row 0 and the first cell of
/// every row start at once, and a finished cell starts the cells of the next row that its row's
/// newly contiguous frontier unblocks.
struct Sweep<'a, CC> {
    lift: &'a MultiLift<CC>,
    completion: OnceVec<OnceVec<()>>,
    min_t: i32,
    /// Rows `0..max_s` are swept.
    max_s: i32,
    bound: Option<Bidegree>,
    failure: Failure,
    span: tracing::Span,
}

/// A cell that started on a thread inside a guarded fan-out, sent back to the sweep's own thread to
/// be spawned again, with the sender it should keep using.
struct Retry {
    b: Bidegree,
    sender: mpsc::Sender<Self>,
}

impl<CC: ChainComplex + Sync> Sweep<'_, CC> {
    /// One past the last `t` swept in row `s`.
    fn max_t(&self, s: i32) -> i32 {
        let mut t = self.lift.target.module(s).max_computed_degree() + 1;
        if let Some(bound) = self.bound {
            // Stem profile `n <= bound.n()`, i.e. `t <= bound.n() + s`, exclusive upper bound.
            t = std::cmp::min(t, bound.n() + s + 1);
        }
        t
    }

    /// Sweep every cell: start the cells with no dependencies, then spawn again any cell handed
    /// back by [`Self::spawn`], until no cell task is left.
    fn run(&self) {
        maybe_rayon::in_place_scope(|scope| {
            let (sender, receiver) = mpsc::channel();
            for t in (self.min_t..self.max_t(0)).rev() {
                self.spawn(scope, Bidegree::s_t(0, t), sender.clone());
            }
            for s in 1..self.max_s {
                if self.min_t < self.max_t(s) {
                    self.spawn(scope, Bidegree::s_t(s, self.min_t), sender.clone());
                }
            }
            // Every cell task holds a sender, so this loop ends once no cell is left to run.
            drop(sender);
            while let Ok(Retry { b, sender }) = receiver.recv() {
                self.spawn(scope, b, sender);
            }
        });
    }

    /// Spawn cell `b` as a task that runs it and then spawns the cells of the next row its frontier
    /// unblocks. A task that starts inside another cell's fan-out sends `b` back through `sender`
    /// instead of running it there.
    fn spawn<'s>(
        &'s self,
        scope: &maybe_rayon::Scope<'s>,
        b: Bidegree,
        sender: mpsc::Sender<Retry>,
    ) {
        scope.spawn(move |scope| {
            let _span = self.span.enter();
            // This thread stole the cell while waiting inside a fan-out of another cell. Running it
            // here would hold that fan-out up until this whole cell is done, so hand it back to be
            // spawned again from outside: an idle thread will pick it up.
            if cfg!(feature = "concurrent") && parallel::is_in_parallel() {
                sender
                    .send(Retry {
                        b,
                        sender: sender.clone(),
                    })
                    .unwrap();
                return;
            }
            let frontier = self
                .lift
                .step_cell(b, &self.completion, self.min_t, &self.failure);

            // Cells `(s + 1, t')` need row `s` done below `t'`; the newly contiguous frontier
            // `[start, end)` of row `s` unblocks `t'` in `start + 1..=end`. Spawn them highest
            // first, so the lowest (most depended-on) runs first on this thread.
            let next_s = b.s() + 1;
            if next_s < self.max_s {
                let end = std::cmp::min(frontier.end + 1, self.max_t(next_s));
                for t in (frontier.start + 1..end).rev() {
                    self.spawn(scope, Bidegree::s_t(next_s, t), sender.clone());
                }
            }
        });
    }
}

/// The first [`LiftError`] of a sweep, plus a flag that tells the remaining cells to stop.
#[derive(Default)]
struct Failure {
    stop: AtomicBool,
    first: OnceLock<LiftError>,
}

impl Failure {
    /// Whether some cell has failed, so the remaining cells should do no work.
    fn is_set(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Record `error` and tell the remaining cells to stop.
    fn set(&self, error: LiftError) {
        // Concurrent failures race for `first`; any of them is a correct report.
        let _ = self.first.set(error);
        self.stop.store(true, Ordering::Relaxed);
    }

    /// The outcome of the sweep: the recorded error, if any cell failed.
    fn into_result(self) -> Result<(), LiftError> {
        match self.first.into_inner() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chain_complex::FreeChainComplex, resolution_homomorphism::ResolutionHomomorphism,
        utils::construct_standard,
    };

    /// Batching lifts through a target other than the one they were built against would solve them
    /// with the wrong quasi-inverse, so [`MultiLift::new`] rejects it up front.
    #[test]
    #[should_panic(expected = "must lift through the same target complex")]
    fn rejects_foreign_target() {
        let res = Arc::new(construct_standard::<false, _, _>("S_2", None).unwrap());
        let other = Arc::new(construct_standard::<false, _, _>("S_2", None).unwrap());
        let bound = Bidegree::n_s(4, 4);
        res.compute_through_stem(bound);
        other.compute_through_stem(bound);

        let hom = Arc::new(ResolutionHomomorphism::from_class(
            String::new(),
            Arc::clone(&res),
            Arc::clone(&res),
            Bidegree::n_s(0, 1),
            &[1],
        ));
        MultiLift::new(other, vec![hom as Arc<dyn Liftable>]);
    }

    /// A target that cannot lift at some bidegree (here, a Nassau save with quasi-inverses deleted)
    /// makes the sweep return an error naming that bidegree, instead of panicking on a worker and
    /// leaving the caller waiting.
    #[test]
    fn missing_quasi_inverse_is_an_error() {
        let tempdir = tempfile::TempDir::new().unwrap();
        let res = Arc::new(
            crate::utils::construct_nassau("S_2", Some(tempdir.path().to_owned())).unwrap(),
        );
        res.compute_through_stem(Bidegree::n_s(12, 6));

        /// Delete the quasi-inverse groups at `s = 2` under `dir`, returning how many there were.
        fn delete_qis_at_s2(dir: &std::path::Path) -> usize {
            let mut deleted = 0;
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if !path.is_dir() {
                    continue;
                }
                let in_qi = path.parent().and_then(|p| p.file_name()) == Some("qi".as_ref());
                if in_qi && path.file_name().unwrap().to_str().unwrap().ends_with("_s2") {
                    std::fs::remove_dir_all(&path).unwrap();
                    deleted += 1;
                } else {
                    deleted += delete_qis_at_s2(&path);
                }
            }
            deleted
        }
        let deleted = delete_qis_at_s2(tempdir.path());
        assert!(deleted > 0);

        let h0 = Arc::new(ResolutionHomomorphism::from_class(
            String::new(),
            Arc::clone(&res),
            Arc::clone(&res),
            Bidegree::n_s(0, 1),
            &[1],
        ));
        let error = MultiLift::new(res, vec![h0 as Arc<dyn Liftable>])
            .extend_all()
            .unwrap_err();
        assert_eq!(error.b.s(), 2, "{error}");
        assert!(error.to_string().contains("failed to lift"));
    }

    /// The point of [`MultiLift`]: with quasi-inverses recomputed on demand, a batch of maps
    /// recomputes each quasi-inverse once, not once per map.
    #[test]
    fn quasi_inverse_recomputed_once_per_bidegree() {
        let max = Bidegree::n_s(20, 8);
        // A Nassau resolution with no save directory recomputes every quasi-inverse it applies.
        let product_maps = || {
            let res = Arc::new(crate::utils::construct_nassau("S_2", None).unwrap());
            res.compute_through_stem(max);
            let maps: Vec<_> = res
                .iter_nonzero_stem()
                .flat_map(|b| (0..res.number_of_gens_in_bidegree(b)).map(move |i| (b, i)))
                .map(|(b, i)| {
                    let mut class = vec![0; res.number_of_gens_in_bidegree(b)];
                    class[i] = 1;
                    Arc::new(ResolutionHomomorphism::from_class(
                        String::new(),
                        Arc::clone(&res),
                        Arc::clone(&res),
                        b,
                        &class,
                    ))
                })
                .collect();
            res.qi_recomputes.clear();
            (res, maps)
        };

        let (res, maps) = product_maps();
        let liftables = maps
            .iter()
            .map(|m| Arc::clone(m) as Arc<dyn Liftable>)
            .collect();
        MultiLift::new(Arc::clone(&res), liftables)
            .extend_all()
            .unwrap();
        assert!(res.qi_recomputes.len() > 10);
        for entry in res.qi_recomputes.iter() {
            assert_eq!(
                *entry.value(),
                1,
                "quasi-inverse at {} recomputed",
                entry.key()
            );
        }

        // Extending the same maps one at a time recomputes the shared quasi-inverses repeatedly, so
        // the count above is a real check.
        let (res, maps) = product_maps();
        for map in &maps {
            map.extend_all();
        }
        assert!(res.qi_recomputes.iter().any(|entry| *entry.value() > 1));
    }
}
