//! The dense state vector [`StateVectorSim`](crate::StateVectorSim) runs
//! on, and the `U` gate with its modifiers as a 2×2 matrix, which every
//! dense backend (scalar, SIMD, GPU, the Clifford tier) builds its kernels
//! from.

use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::backend::MAX_STATE_BYTES;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Unitary<F> {
    pub(crate) theta: F,
    pub(crate) phi: F,
    pub(crate) lambda: F,
}

impl<F> Unitary<F> {
    pub(crate) const fn new(theta: F, phi: F, lambda: F) -> Self {
        Self { theta, phi, lambda }
    }
}

impl<F: Float> Unitary<F> {
    pub(crate) fn matrix(&self) -> [[Complex<F>; 2]; 2] {
        let two = F::one() + F::one();
        let c = (self.theta / two).cos();
        let s = (self.theta / two).sin();
        // OpenQASM's built-in `U` carries a global phase of e^{iθ/2}
        // relative to the bare Bloch/ZYZ form (docs/gates.rst:304). It is
        // unobservable for an uncontrolled gate, but becomes a *relative*
        // phase once `U` is controlled — e.g. `cx = ctrl @ x` where
        // `x = U(π,0,π); gphase(-π/2)`. Omitting it makes every controlled
        // standard-library gate wrong by a phase, so it must live here.
        let gp = Complex::from_polar(F::one(), self.theta / two);
        let m00 = gp * Complex::new(c, F::zero());
        let m01 = gp * -Complex::from_polar(s, self.lambda);
        let m10 = gp * Complex::from_polar(s, self.phi);
        let m11 = gp * Complex::from_polar(c, self.phi + self.lambda);
        [[m00, m01], [m10, m11]]
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Gate<F> {
    pub(crate) unitary: Unitary<F>,
    pub(crate) controls: Vec<usize>,
    pub(crate) neg_controls: Vec<usize>,
    pub(crate) power: F,
}

impl<F: Float> Gate<F> {
    pub(crate) fn new(unitary: Unitary<F>) -> Self {
        Self {
            unitary,
            controls: Vec::new(),
            neg_controls: Vec::new(),
            power: F::one(),
        }
    }

    pub(crate) fn ctrl(mut self, q: usize) -> Self {
        self.controls.push(q);
        self
    }

    pub(crate) fn neg_ctrl(mut self, q: usize) -> Self {
        self.neg_controls.push(q);
        self
    }

    #[cfg(test)]
    pub(crate) fn inv(mut self) -> Self {
        self.power = -self.power;
        self
    }

    pub(crate) fn pow(mut self, k: F) -> Self {
        self.power = self.power * k;
        self
    }

    pub(crate) fn matrix(&self) -> [[Complex<F>; 2]; 2] {
        let m = self.unitary.matrix();
        if self.power == F::one() {
            return m;
        }
        matrix_pow(m, self.power)
    }
}

impl<F: Float> From<Unitary<F>> for Gate<F> {
    fn from(u: Unitary<F>) -> Self {
        Self::new(u)
    }
}

/// A gate's 2×2 matrix, by the kernel that applies it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Shape<F> {
    General([[Complex<F>; 2]; 2]),
    /// `diag(d0, d1)`: Z, S, T, P, RZ, and with controls CZ, CP, CRZ.
    Diagonal(Complex<F>, Complex<F>),
    /// `[[0, m01], [m10, 0]]`: X, Y, and with controls CX, CY.
    AntiDiagonal(Complex<F>, Complex<F>),
}

impl<F: Float> Shape<F> {
    /// Classify `m`. Matrices built from `U(θ, φ, λ)` carry rounding noise
    /// (X has cos(π/2) ≈ 6.1e-17 on its diagonal), so entries within a few
    /// machine epsilons of zero count as zero.
    pub(crate) fn of(m: [[Complex<F>; 2]; 2]) -> Self {
        let tol = F::epsilon() * F::from(4).unwrap();
        let zero = |z: Complex<F>| z.re.abs() < tol && z.im.abs() < tol;
        if zero(m[0][1]) && zero(m[1][0]) {
            Shape::Diagonal(m[0][0], m[1][1])
        } else if zero(m[0][0]) && zero(m[1][1]) {
            Shape::AntiDiagonal(m[0][1], m[1][0])
        } else {
            Shape::General(m)
        }
    }
}

/// The amplitudes a gate updates, as runs of [`len`](Self::len) consecutive
/// indices: the runs of a `2^bits` index range whose bits in a mask hold
/// fixed values. No bit below the lowest fixed one is fixed, so a run is as
/// long as that bit allows, and the runs that fail the mask are never
/// visited.
///
/// For a gate on `target`, the mask is the target and the controls, and
/// the target bit is clear: each run pairs element-wise with the run at
/// `start | 1 << target`, `2^target` further on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Runs {
    /// The fixed bits and the bits within a run.
    skip: usize,
    /// The fixed bits that are set.
    set: usize,
    len: usize,
    count: usize,
}

impl Runs {
    /// The runs of `0..2^bits` whose bits in `mask` equal those in `set`
    /// (`set` ⊆ `mask` < `2^bits`).
    pub(crate) fn new(bits: usize, mask: usize, set: usize) -> Self {
        let shift = if mask == 0 {
            bits
        } else {
            mask.trailing_zeros() as usize
        };
        let len = 1 << shift;
        Runs {
            skip: mask | (len - 1),
            set,
            len,
            count: 1 << (bits - shift - mask.count_ones() as usize),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Each run's first index, ascending. From one start to the next, the
    /// free bits count up by one: with every fixed and in-run bit set, a
    /// `+ 1` carries through them to the next free bit.
    pub(crate) fn starts(&self) -> impl Iterator<Item = usize> {
        let Runs { skip, set, .. } = *self;
        std::iter::successors(Some(set), move |&s| Some(((s | skip) + 1) & !skip | set))
            .take(self.count)
    }
}

/// A bit mask of qubit positions.
pub(crate) fn mask(qubits: impl IntoIterator<Item = usize>) -> usize {
    qubits.into_iter().fold(0, |m, q| m | 1 << q)
}

/// Apply `shape` to the runs of `state` (the whole state or one block) that
/// `runs` picks, each paired with the run `t` further on.
fn apply_runs<F: Float>(shape: &Shape<F>, runs: &Runs, t: usize, state: &mut [Complex<F>]) {
    let len = runs.len();
    for s in runs.starts() {
        let (lo, hi) = state.split_at_mut(s | t);
        apply_pair(shape, &mut lo[s..s + len], &mut hi[..len]);
    }
}

/// Apply `shape` to the run `a` (target clear) and its partner `b` (target
/// set): `a' = m00·a + m01·b`, `b' = m10·a + m11·b`.
fn apply_pair<F: Float>(shape: &Shape<F>, a: &mut [Complex<F>], b: &mut [Complex<F>]) {
    match *shape {
        Shape::General(m) => {
            for (x, y) in a.iter_mut().zip(b) {
                let (p, q) = (*x, *y);
                *x = m[0][0] * p + m[0][1] * q;
                *y = m[1][0] * p + m[1][1] * q;
            }
        }
        Shape::Diagonal(d0, d1) => {
            scale(a, d0);
            scale(b, d1);
        }
        Shape::AntiDiagonal(m01, m10) => {
            for (x, y) in a.iter_mut().zip(b) {
                let (p, q) = (*x, *y);
                *x = m01 * q;
                *y = m10 * p;
            }
        }
    }
}

/// Multiply `xs` by `c`, unless `c` is exactly 1.
fn scale<F: Float>(xs: &mut [Complex<F>], c: Complex<F>) {
    if !c.is_one() {
        xs.iter_mut().for_each(|x| *x = *x * c);
    }
}

fn matrix_pow<F: Float>(m: [[Complex<F>; 2]; 2], k: F) -> [[Complex<F>; 2]; 2] {
    let two = F::one() + F::one();
    let four = two + two;
    let tr = m[0][0] + m[1][1];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let disc = tr * tr - det.scale(four);
    let tol = F::epsilon().sqrt();
    let two_c = Complex::new(two, F::zero());
    if disc.norm() < tol {
        let lambda = tr / two_c;
        let lk = lambda.powf(k);
        let zero = Complex::zero();
        return [[lk, zero], [zero, lk]];
    }
    let sqrt_disc = disc.sqrt();
    let l1 = (tr + sqrt_disc) / two_c;
    let l2 = (tr - sqrt_disc) / two_c;
    let l1k = l1.powf(k);
    let l2k = l2.powf(k);
    let denom = l1 - l2;
    let mut out = [[Complex::zero(); 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let iden = if i == j {
                Complex::one()
            } else {
                Complex::zero()
            };
            let m_minus_l2 = m[i][j] - l2 * iden;
            let m_minus_l1 = m[i][j] - l1 * iden;
            out[i][j] = (l1k * m_minus_l2 - l2k * m_minus_l1) / denom;
        }
    }
    out
}

#[derive(Debug, Clone)]
pub(crate) struct StateVector<F> {
    state: Vec<Complex<F>>,
    size: usize,
    global_phase: F,
}

impl<F: Float> StateVector<F> {
    /// Allocate the |0…0⟩ state for `size` qubits, or `None` if its
    /// `2^size`-amplitude vector cannot be allocated: the length overflows
    /// `usize`, its byte size exceeds [`MAX_STATE_BYTES`], or the allocator
    /// can't satisfy the request. Callers fail gracefully on oversized
    /// circuits instead of aborting on an infallible allocation.
    pub(crate) fn try_zero(size: usize) -> Option<Self> {
        let len = 1usize.checked_shl(size as u32)?;
        // On an overcommitting allocator the `try_reserve_exact` below can be
        // granted for a multi-TiB vector and only OOM-kill the process when
        // `resize` faults in the pages. Refuse allocations past the ceiling so
        // callers fail gracefully instead.
        let bytes = (len as u64).checked_mul(std::mem::size_of::<Complex<F>>() as u64)?;
        if bytes > MAX_STATE_BYTES {
            return None;
        }
        let mut state: Vec<Complex<F>> = Vec::new();
        state.try_reserve_exact(len).ok()?;
        state.resize(len, Complex::zero());
        state[0] = Complex::one();
        Some(Self {
            state,
            size,
            global_phase: F::zero(),
        })
    }

    /// Like [`try_zero`](Self::try_zero) but panics if the state vector
    /// cannot be allocated.
    #[cfg(test)]
    pub(crate) fn zero(size: usize) -> Self {
        Self::try_zero(size).expect("state vector allocation")
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Reset in place to |0…0⟩ without reallocating — all amplitudes zeroed,
    /// `[0] = 1`, global phase cleared. Lets a simulator start a fresh shot on
    /// its existing buffer.
    pub(crate) fn zero_in_place(&mut self) {
        self.state.iter_mut().for_each(|a| *a = Complex::zero());
        self.state[0] = Complex::one();
        self.global_phase = F::zero();
    }

    pub(crate) fn state(&self) -> &[Complex<F>] {
        &self.state
    }

    /// Mutable access to the raw amplitudes. Callers are responsible for
    /// keeping the state normalized (e.g. measurement collapse).
    pub(crate) fn state_mut(&mut self) -> &mut [Complex<F>] {
        &mut self.state
    }

    pub(crate) fn global_phase(&self) -> F {
        self.global_phase
    }

    pub(crate) fn gphase(&mut self, gamma: F) {
        self.global_phase = self.global_phase + gamma;
    }

    #[cfg(test)]
    pub(crate) fn resolve(&mut self) {
        if self.global_phase == F::zero() {
            return;
        }
        let phase = Complex::from_polar(F::one(), self.global_phase);
        for a in self.state.iter_mut() {
            *a = *a * phase;
        }
        self.global_phase = F::zero();
    }

    #[cfg(test)]
    pub(crate) fn apply_unitary(&mut self, u: &Unitary<F>, target: usize) {
        self.apply(&Gate::new(*u), target);
    }

    pub(crate) fn apply(&mut self, gate: &Gate<F>, target: usize) {
        assert!(target < self.size, "target qubit out of range");
        assert!(
            !gate.controls.contains(&target) && !gate.neg_controls.contains(&target),
            "target qubit overlaps a control",
        );
        for &c in &gate.controls {
            assert!(c < self.size, "control qubit out of range");
        }
        for &c in &gate.neg_controls {
            assert!(c < self.size, "neg_control qubit out of range");
        }

        let shape = Shape::of(gate.matrix());
        let t = 1usize << target;
        let controls = mask(gate.controls.iter().copied());
        let neg = mask(gate.neg_controls.iter().copied());
        let runs = Runs::new(self.size, t | controls | neg, controls);
        apply_runs(&shape, &runs, t, &mut self.state);
    }
}

#[cfg(feature = "parallel")]
impl<F: Float + Send + Sync> StateVector<F> {
    /// Rayon-parallel equivalent of [`apply`](Self::apply): the state splits
    /// into independent blocks (see [`BlockRuns`]), which run in parallel.
    pub(crate) fn par_apply(&mut self, gate: &Gate<F>, target: usize) {
        use rayon::prelude::*;

        assert!(target < self.size, "target qubit out of range");
        assert!(
            !gate.controls.contains(&target) && !gate.neg_controls.contains(&target),
            "target qubit overlaps a control",
        );
        for &c in &gate.controls {
            assert!(c < self.size, "control qubit out of range");
        }
        for &c in &gate.neg_controls {
            assert!(c < self.size, "neg_control qubit out of range");
        }

        let shape = Shape::of(gate.matrix());
        let t = 1usize << target;
        let controls = mask(gate.controls.iter().copied());
        let neg = mask(gate.neg_controls.iter().copied());
        let blocks = BlockRuns::new(self.size, target, controls, neg);
        self.state
            .par_chunks_mut(blocks.len())
            .enumerate()
            .filter(|&(block, _)| blocks.selects(block))
            .for_each(|(_, block)| apply_runs(&shape, &blocks.runs, t, block));
    }
}

/// log₂ of the fewest amplitudes a parallel task gets (unless the whole
/// state is smaller), so that tasks don't shrink to a few amplitudes. The
/// tests' small states still split into many blocks.
#[cfg(feature = "parallel")]
const MIN_BLOCK_BITS: usize = if cfg!(test) { 2 } else { 12 };

/// A gate's [`Runs`] split into blocks, for kernels that hand out one block
/// per parallel task. A block holds both halves of every pair in it (it is
/// at least `2·2^target` long) and at least `2^MIN_BLOCK_BITS` amplitudes. A
/// block is selected if the controls above it hold at its base; within it,
/// the target and the controls below pick the runs. The runs are as long as
/// the whole state's, so the serial and parallel paths split the work into
/// SIMD lanes alike.
#[cfg(feature = "parallel")]
#[derive(Debug, Clone)]
pub(crate) struct BlockRuns {
    /// log₂ of the block length.
    bits: usize,
    /// Control bits above a block, and the set ones among them.
    high: usize,
    high_set: usize,
    /// The runs within a block, as offsets from its start.
    pub(crate) runs: Runs,
}

#[cfg(feature = "parallel")]
impl BlockRuns {
    /// The blocks and runs a gate on `target` updates in a state of
    /// `2^state_bits` amplitudes (`controls` and `neg` are bit masks).
    pub(crate) fn new(state_bits: usize, target: usize, controls: usize, neg: usize) -> Self {
        let bits = (target + 1).max(MIN_BLOCK_BITS).min(state_bits);
        let fixed = 1 << target | controls | neg;
        let inside = (1usize << bits) - 1;
        BlockRuns {
            bits,
            high: fixed & !inside,
            high_set: controls & !inside,
            runs: Runs::new(bits, fixed & inside, controls & inside),
        }
    }

    /// The block length.
    pub(crate) fn len(&self) -> usize {
        1 << self.bits
    }

    /// Whether the controls above the blocks hold in block `block`.
    pub(crate) fn selects(&self, block: usize) -> bool {
        (block << self.bits) & self.high == self.high_set
    }
}

/// What the run-based kernels are checked against.
#[cfg(test)]
pub(crate) mod oracle {
    use num_complex::Complex;
    use std::f64::consts::{FRAC_PI_2, PI};

    /// Gates as `(θ, φ, λ, power)`, covering every [`Shape`](super::Shape)
    /// and the kernels' "phase is exactly 1" cases.
    pub(crate) const GATES: [(f64, f64, f64, f64); 9] = [
        (FRAC_PI_2, 0.0, PI, 1.0),       // h: general
        (0.3, 0.2, 0.1, 1.0),            // general
        (0.0, 0.0, 0.7, 1.0),            // rz/p: diag(1, e^{iλ}), first entry exactly 1
        (0.0, 0.0, 0.7, 0.5),            // a diagonal to a power
        (2.0 * PI, 0.3, 0.4, 1.0),       // diagonal, neither entry exactly 1
        (PI, 0.0, PI, 1.0),              // x: anti-diagonal
        (PI, FRAC_PI_2, FRAC_PI_2, 1.0), // y
        (PI, 0.0, PI, -1.0),             // inv @ x
        (PI, 0.0, PI, 3.0),              // pow(3) @ x
    ];

    /// `(target, controls, neg_controls)` on `n` qubits: every target
    /// uncontrolled, with each other qubit as a positive or a negative
    /// control, and with each pair of other qubits as two positive
    /// controls (CCX) or a positive and a negative one.
    pub(crate) fn placements(n: usize) -> Vec<(usize, Vec<usize>, Vec<usize>)> {
        let mut out = Vec::new();
        for t in 0..n {
            out.push((t, vec![], vec![]));
            for c in (0..n).filter(|&c| c != t) {
                out.push((t, vec![c], vec![]));
                out.push((t, vec![], vec![c]));
                for d in (c + 1..n).filter(|&d| d != t) {
                    out.push((t, vec![c, d], vec![]));
                    out.push((t, vec![d], vec![c]));
                }
            }
        }
        out
    }

    /// A state of `n` qubits with a different amplitude at every index.
    pub(crate) fn state(n: usize) -> Vec<Complex<f64>> {
        (0..1 << n)
            .map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.91 + 0.5).cos()))
            .collect()
    }

    /// The per-element loop the run-based kernels replaced: every index,
    /// each control tested.
    pub(crate) fn apply(
        state: &mut [Complex<f64>],
        m: [[Complex<f64>; 2]; 2],
        target: usize,
        controls: &[usize],
        neg: &[usize],
    ) {
        let t = 1 << target;
        for i in (0..state.len()).filter(|i| i & t == 0) {
            if controls.iter().any(|&c| i >> c & 1 == 0) || neg.iter().any(|&c| i >> c & 1 == 1) {
                continue;
            }
            let (a, b) = (state[i], state[i | t]);
            state[i] = m[0][0] * a + m[0][1] * b;
            state[i | t] = m[1][0] * a + m[1][1] * b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-10;

    fn close(a: Complex<f64>, b: Complex<f64>) -> bool {
        (a - b).norm() < TOL
    }

    fn states_close(a: &[Complex<f64>], b: &[Complex<f64>]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| close(*x, *y))
    }

    /// Compare `actual` to an `ideal` state up to a single global phase.
    /// The built-in `U` matches each standard gate only up to e^{iθ/2}
    /// (docs/gates.rst), so uncontrolled-gate states are equal to the
    /// textbook result modulo an unobservable global phase.
    fn states_close_up_to_phase(actual: &[Complex<f64>], ideal: &[Complex<f64>]) -> bool {
        if actual.len() != ideal.len() {
            return false;
        }
        let phase = ideal
            .iter()
            .zip(actual)
            .find(|(b, _)| b.norm() > 1e-9)
            .map(|(b, a)| a / b)
            .unwrap_or(Complex::new(1.0, 0.0));
        ideal.iter().zip(actual).all(|(b, a)| close(*a, phase * b))
    }

    fn pauli_x() -> Unitary<f64> {
        Unitary::new(std::f64::consts::PI, 0.0, std::f64::consts::PI)
    }

    fn hadamard() -> Unitary<f64> {
        Unitary::new(std::f64::consts::FRAC_PI_2, 0.0, std::f64::consts::PI)
    }

    #[test]
    fn state_vector_zero_is_ground_state() {
        let sv: StateVector<f64> = StateVector::zero(2);
        assert_eq!(sv.size(), 2);
        assert_eq!(sv.state().len(), 4);
        assert!(close(sv.state()[0], Complex::new(1.0, 0.0)));
        for amp in &sv.state()[1..] {
            assert!(close(*amp, Complex::zero()));
        }
        assert_eq!(sv.global_phase(), 0.0);
    }

    #[test]
    fn unitary_pauli_x_matrix() {
        // `U(π, 0, π)` is Pauli-X times the built-in `U`'s e^{iθ/2} global
        // phase, i.e. e^{iπ/2}·X = i·X (docs/gates.rst). The standard
        // library recovers a phaseless `x` with a trailing `gphase(-π/2)`.
        let m = pauli_x().matrix();
        assert!(close(m[0][0], Complex::zero()));
        assert!(close(m[0][1], Complex::new(0.0, 1.0)));
        assert!(close(m[1][0], Complex::new(0.0, 1.0)));
        assert!(close(m[1][1], Complex::zero()));
    }

    #[test]
    fn apply_x_flips_ground_state() {
        let mut sv: StateVector<f64> = StateVector::zero(2);
        sv.apply_unitary(&pauli_x(), 0);
        let expected = [
            Complex::zero(),
            Complex::new(1.0, 0.0),
            Complex::zero(),
            Complex::zero(),
        ];
        assert!(states_close_up_to_phase(sv.state(), &expected));
    }

    #[test]
    fn hadamard_squared_is_identity() {
        let mut sv: StateVector<f64> = StateVector::zero(1);
        sv.apply_unitary(&hadamard(), 0);
        sv.apply_unitary(&hadamard(), 0);
        let expected = [Complex::new(1.0, 0.0), Complex::zero()];
        assert!(states_close_up_to_phase(sv.state(), &expected));
    }

    #[test]
    fn inv_then_apply_cancels_x() {
        let mut sv: StateVector<f64> = StateVector::zero(1);
        sv.apply_unitary(&pauli_x(), 0);
        sv.apply(&Gate::new(pauli_x()).inv(), 0);
        let expected = [Complex::new(1.0, 0.0), Complex::zero()];
        assert!(states_close(sv.state(), &expected));
    }

    #[test]
    fn pow_half_squared_equals_x() {
        let mut sv: StateVector<f64> = StateVector::zero(1);
        sv.apply(&Gate::new(pauli_x()).pow(0.5), 0);
        sv.apply(&Gate::new(pauli_x()).pow(0.5), 0);
        let expected = [Complex::zero(), Complex::new(1.0, 0.0)];
        assert!(states_close_up_to_phase(sv.state(), &expected));
    }

    #[test]
    fn ctrl_x_is_cnot() {
        let mut sv: StateVector<f64> = StateVector::zero(2);
        sv.apply_unitary(&pauli_x(), 0);
        sv.apply(&Gate::new(pauli_x()).ctrl(0), 1);
        let mut expected = [Complex::zero(); 4];
        expected[3] = Complex::new(1.0, 0.0);
        assert!(states_close_up_to_phase(sv.state(), &expected));
    }

    #[test]
    fn ctrl_x_no_op_when_control_zero() {
        let mut sv: StateVector<f64> = StateVector::zero(2);
        sv.apply(&Gate::new(pauli_x()).ctrl(0), 1);
        let mut expected = [Complex::zero(); 4];
        expected[0] = Complex::new(1.0, 0.0);
        assert!(states_close(sv.state(), &expected));
    }

    #[test]
    fn neg_ctrl_x_fires_when_control_zero() {
        let mut sv: StateVector<f64> = StateVector::zero(2);
        sv.apply(&Gate::new(pauli_x()).neg_ctrl(0), 1);
        let mut expected = [Complex::zero(); 4];
        expected[2] = Complex::new(1.0, 0.0);
        assert!(states_close_up_to_phase(sv.state(), &expected));
    }

    #[test]
    fn gphase_accumulates_without_touching_state() {
        let mut sv: StateVector<f64> = StateVector::zero(1);
        let snapshot: Vec<Complex<f64>> = sv.state().to_vec();
        sv.gphase(0.5);
        sv.gphase(0.25);
        assert!((sv.global_phase() - 0.75).abs() < TOL);
        assert!(states_close(sv.state(), &snapshot));
    }

    #[test]
    fn resolve_bakes_phase_into_amplitudes() {
        let mut sv: StateVector<f64> = StateVector::zero(1);
        sv.gphase(std::f64::consts::FRAC_PI_2);
        sv.resolve();
        assert_eq!(sv.global_phase(), 0.0);
        let expected = [Complex::new(0.0, 1.0), Complex::zero()];
        assert!(states_close(sv.state(), &expected));
    }

    #[test]
    fn apply_does_not_disturb_accumulated_phase() {
        let mut sv: StateVector<f64> = StateVector::zero(1);
        sv.gphase(0.3);
        sv.apply_unitary(&pauli_x(), 0);
        assert!((sv.global_phase() - 0.3).abs() < TOL);
    }

    /// Every run start, expanded to its indices, is exactly the indices
    /// that satisfy the mask, in order.
    #[test]
    fn runs_cover_exactly_the_matching_indices() {
        let bits = 6;
        for mask in 0..1usize << bits {
            for set in (0..1usize << bits).filter(|s| s & !mask == 0) {
                let runs = Runs::new(bits, mask, set);
                let got: Vec<usize> = runs.starts().flat_map(|s| s..s + runs.len()).collect();
                let want: Vec<usize> = (0..1 << bits).filter(|i| i & mask == set).collect();
                assert_eq!(got, want, "mask {mask:#b}, set {set:#b}");
            }
        }
    }

    /// The oracle's gates reach every kernel, in both precisions: rounding
    /// noise doesn't push X off the anti-diagonal path.
    #[test]
    fn oracle_gates_cover_every_shape() {
        fn kinds<F: Float>() -> Vec<&'static str> {
            let cast = |x: f64| F::from(x).unwrap();
            oracle::GATES
                .iter()
                .map(|&(theta, phi, lambda, power)| {
                    let u = Unitary::new(cast(theta), cast(phi), cast(lambda));
                    match Shape::of(Gate::new(u).pow(cast(power)).matrix()) {
                        Shape::General(_) => "general",
                        Shape::Diagonal(d0, d1) => match (d0.is_one(), d1.is_one()) {
                            (true, false) => "diagonal, first is 1",
                            (false, false) => "diagonal",
                            _ => "diagonal, second is 1",
                        },
                        Shape::AntiDiagonal(..) => "anti-diagonal",
                    }
                })
                .collect()
        }
        let want = [
            "general",
            "general",
            "diagonal, first is 1",
            "diagonal, first is 1",
            "diagonal",
            "anti-diagonal",
            "anti-diagonal",
            "anti-diagonal",
            "anti-diagonal",
        ];
        assert_eq!(kinds::<f64>(), want);
        assert_eq!(kinds::<f32>(), want);
    }

    /// The gate `oracle::GATES[k]` with `controls` and `neg_controls`.
    fn oracle_gate(k: usize, controls: &[usize], neg: &[usize]) -> Gate<f64> {
        let (theta, phi, lambda, power) = oracle::GATES[k];
        let mut gate = Gate::new(Unitary::new(theta, phi, lambda)).pow(power);
        gate.controls = controls.to_vec();
        gate.neg_controls = neg.to_vec();
        gate
    }

    /// A 6-qubit state vector (runs of 1 to 32 amplitudes) of distinct
    /// amplitudes.
    fn oracle_state() -> StateVector<f64> {
        StateVector {
            state: oracle::state(6),
            size: 6,
            global_phase: 0.0,
        }
    }

    #[test]
    fn apply_matches_the_per_element_loop() {
        for k in 0..oracle::GATES.len() {
            for (target, controls, neg) in oracle::placements(6) {
                let gate = oracle_gate(k, &controls, &neg);
                let mut sv = oracle_state();
                sv.apply(&gate, target);
                let mut want = oracle::state(6);
                oracle::apply(&mut want, gate.matrix(), target, &controls, &neg);
                assert!(
                    states_close(sv.state(), &want),
                    "gate {k}, target {target}, controls {controls:?}, neg {neg:?}",
                );
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn par_apply_matches_apply_for_each_target() {
        // Every gate shape on every placement of the target and the
        // controls gives the same state serially and in parallel.
        for k in 0..oracle::GATES.len() {
            for (target, controls, neg) in oracle::placements(6) {
                let gate = oracle_gate(k, &controls, &neg);
                let mut serial = oracle_state();
                let mut parallel = oracle_state();
                serial.apply(&gate, target);
                parallel.par_apply(&gate, target);
                assert_eq!(
                    serial.state(),
                    parallel.state(),
                    "gate {k}, target {target}, controls {controls:?}, neg {neg:?}",
                );
            }
        }
    }
}
