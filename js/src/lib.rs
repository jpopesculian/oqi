//! JavaScript (wasm-bindgen) bindings for the oqi compiler and VM.
//!
//! Exposes a minimal API: [`compile`] (program → bytecode + disassembly),
//! [`run`] (program → simulated results) and [`sample`] (program →
//! per-output histograms over many shots). Each takes a program as
//! OpenQASM source text or as bytecode (a `Uint8Array` from `compile`).
//! `run` and `sample` can call host-supplied
//! `extern` implementations (the `externs` option), synchronous or
//! Promise-returning. Includes are limited to the embedded `stdgates.inc`;
//! file includes are rejected. Errors surface as thrown JS `Error`s whose
//! message is the rendered diagnostic, with the diagnostic's `code` and,
//! when it points into the source, its `span`.
//!
//! The TypeScript types of the options and results are declared in
//! [`TYPES`]; doc comments on exported items become the `.d.ts` docs, so
//! they avoid rustdoc link syntax.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use oqi_compile::{Compiler, IncludeResolver, LibOnlyResolver, Program, TableTimings};
use oqi_vm::{
    BackendSpec, DEFAULT_SEED, ErrorKind, ExternProvider, HostValue, Runner, Value, ValueTy,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// Name used for the root source in rendered diagnostics.
const SOURCE_NAME: &str = "<source>";

/// TypeScript declarations for the options and results, which wasm-bindgen
/// only sees as `JsValue`s.
#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
/** A value as JavaScript sees it: booleans and numbers natively; integers
 * beyond 2^53 and other types (bit registers, angles, complex numbers,
 * durations, arrays) as their OpenQASM text. */
export type Value = boolean | number | string;

/** A value for an `input` declaration: a scalar (numbers, booleans, or text
 * such as "0101" for `bit[n]`, "1.5-2im" for `complex`, "100ns" for
 * `duration`), or an array, nested for multi-dimensional arrays. */
export type InputValue = boolean | number | string | InputValue[];

/** A backend, by the CLI's `--backend` names. The multi-threaded `rayon`
 * backends are not available in WebAssembly. */
export type BackendName =
  | "scalar"
  | "simd"
  | "gpu"
  | "prefer-gpu"
  | "auto"
  | "sum"
  | "mps";

/** Amplitude precision of the state-vector simulators. */
export type Precision = "f64" | "f32";

/** A host implementation of an `extern` function. Arguments arrive as
 * values; the return value (or what a returned Promise resolves to) is
 * coerced to the declared return type. */
export type ExternFunction = (...args: Value[]) => Value | void | Promise<Value | void>;

/** Options shared by `run` and `sample`. */
export interface CommonOptions {
  /** Values for the program's `input` declarations, by name. */
  inputs?: Record<string, InputValue>;
  /** Random seed; a given seed reproduces a run or a whole histogram. */
  seed?: number | bigint;
  /** Implementations of the program's `extern` functions, by name. */
  externs?: Record<string, ExternFunction>;
  /** Durations of named operations (`measure` and `reset` reserved) as
   * timing literals ("50ns", "4dt"). Present (even `{}`), it resolves
   * `durationof` at compile time, from these and the program's defcal
   * bodies. Source programs only. */
  timings?: Record<string, string>;
  /** Duration of one `dt`, as a timing literal ("0.5ns"). Source programs
   * only. */
  dt?: string;
  /** The simulator to run on (default "simd"). "prefer-gpu" runs on the
   * GPU when WebGPU is available, else on "simd". */
  backend?: BackendName;
  /** Amplitude precision of the CPU state-vector simulators (default
   * "f64"). The GPU simulator is always "f32". */
  precision?: Precision;
  /** Most stabilizer terms the "auto" and "sum" backends' exact
   * sum-over-Cliffords tier may hold. */
  maxRank?: number;
  /** Largest bond dimension of the "mps" backend; past it the state is
   * truncated. */
  maxBond?: number;
}

/** Options of `run`. */
export interface RunOptions extends CommonOptions {
  /** Include the final state vector in the result. */
  statevector?: boolean;
}

/** Options of `sample`. */
export interface SampleOptions extends CommonOptions {
  /** How many shots to run: 1 to 100 000 (default 1024). */
  shots?: number;
}

/** One qubit's measurement outcome. */
export interface Measurement {
  /** The qubit's index in the program's qubit memory. */
  qubit: number;
  value: boolean;
}

/** One output variable's final value. */
export interface Output {
  name: string;
  value: Value;
}

/** The result of `run`. */
export interface RunResult {
  /** Every measurement, in the order the program made them. */
  measurements: Measurement[];
  /** The program's output variables, in program order. */
  outputs: Output[];
  /** The backend that ran ("prefer-gpu" resolves to "gpu" or "simd"). */
  backend: BackendName;
  /** The amplitude precision that ran. */
  precision: Precision;
  /** The final state vector as interleaved `[re0, im0, re1, im1, ...]`,
   * when `statevector` was requested. */
  statevector?: Float64Array;
}

/** One observed value and how many shots produced it. */
export interface HistogramBar {
  label: string;
  count: number;
}

/** How often each value of one output variable was observed. */
export interface Histogram {
  name: string;
  /** The number of shots counted (equal to `shots`). */
  total: number;
  /** Observed values and their counts, sorted by value. */
  bars: HistogramBar[];
}

/** The result of `sample`. */
export interface SampleResult {
  shots: number;
  /** The backend that ran ("prefer-gpu" resolves to "gpu" or "simd"). */
  backend: BackendName;
  /** The amplitude precision that ran. */
  precision: Precision;
  /** One histogram per output variable, in program order. */
  histograms: Histogram[];
}

/**
 * Run an OpenQASM 3 program once on a simulator. `program` is source text,
 * or bytecode (a `Uint8Array` from `compile`).
 *
 * `options.externs` maps each `extern` function's name to a JS
 * implementation, which may return its result directly or as a `Promise`.
 * Return values are coerced to the declared return type (radians for
 * `angle[n]`, MSB-first "0101" strings for `bit[n]`). An extern with no
 * implementation, or one that throws, aborts the run with an `OqiError`.
 */
export function run(program: string | Uint8Array, options?: RunOptions): Promise<RunResult>;

/**
 * Run an OpenQASM 3 program (source text or bytecode, as for `run`) for many
 * shots, returning a histogram of observed values per output variable. A
 * given `seed` reproduces the whole histogram.
 */
export function sample(program: string | Uint8Array, options?: SampleOptions): Promise<SampleResult>;

/** What `compile`, `run` and `sample` throw for a program error: an
 * `Error` whose message is the rendered diagnostic. */
export interface OqiError extends Error {
  /** The diagnostic's stable code, e.g. "S0001" (syntax), "C0001"
   * (compile), "R0002" (runtime). Absent for errors that are not program
   * diagnostics, such as invalid options. */
  code?: string;
  /** Byte offsets of the offending source text, when the error points into
   * the program's own source. */
  span?: { start: number; end: number };
}
"#;

/// The most shots [`sample`] runs, so a run's time stays bounded in the
/// browser.
const MAX_SHOTS: u32 = 100_000;

/// Shots [`sample`] runs when `shots` is not given.
const DEFAULT_SHOTS: u32 = 1024;

/// Largest integer a JS `number` represents exactly (2^53 - 1).
const MAX_SAFE_INTEGER: u128 = (1 << 53) - 1;

/// The text of a file a diagnostic points into: whatever the include
/// resolver serves (here, no files — only libraries such as `stdgates.inc`).
fn included_file(path: &Path) -> Option<String> {
    LibOnlyResolver
        .resolve_path(path)
        .ok()
        .map(|text| text.into_owned())
}

/// Render any workspace diagnostic against the root source as a thrown JS
/// `Error`. The rendered diagnostic is the `message` and its code the
/// `code`; when the primary label has a real span in the root source (not in
/// an included library), it's attached as a `{ start, end }` byte-offset
/// `span` property so callers (e.g. the playground) can highlight it.
fn diag_err(diag: &dyn oqi_diagnostics::Diagnostic, source: &str) -> JsValue {
    let err = js_sys::Error::new(&oqi_diagnostics::render_to_string(
        diag,
        Path::new(SOURCE_NAME),
        source,
        &included_file,
    ));
    let _ = js_sys::Reflect::set(
        &err,
        &JsValue::from_str("code"),
        &JsValue::from_str(&diag.code().to_string()),
    );
    let in_root = diag
        .path()
        .is_none_or(|path| path == Path::new(SOURCE_NAME));
    if let Some(span) = oqi_diagnostics::primary_span(diag).filter(|_| in_root) {
        let (mut start, mut end) = (span.start, span.end);
        if source.get(start..end).is_some() {
            // Widen a zero-width span (e.g. a parser "expected ';'") to one
            // character so the editor has a visible range. Prefer the char
            // *before* the gap — for a missing `;` the position sits on the
            // following newline, and the token before it is what's relevant.
            if end == start {
                if let Some(c) = source[..start].chars().next_back() {
                    start -= c.len_utf8();
                } else if let Some(c) = source[start..].chars().next() {
                    end = start + c.len_utf8();
                }
            }
            if end > start {
                let obj = js_sys::Object::new();
                let _ = js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("start"),
                    &JsValue::from_f64(start as f64),
                );
                let _ = js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("end"),
                    &JsValue::from_f64(end as f64),
                );
                let _ = js_sys::Reflect::set(&err, &JsValue::from_str("span"), &obj);
            }
        }
    }
    err.into()
}

/// Source → bytecode module. With `timings` supplied (even an empty map),
/// `durationof` is resolved at compile time; otherwise it stays for the VM's
/// runtime pass.
fn build_module(
    source: &str,
    timings: Option<&HashMap<String, String>>,
    dt: Option<&str>,
) -> Result<Program, JsValue> {
    let mut compiler = Compiler::new()
        .include_resolver(&LibOnlyResolver)
        .source_name(SOURCE_NAME);
    if let Some(spec) = dt {
        compiler = compiler.dt(oqi_compile::parse_dt(spec).map_err(|e| diag_err(&e, source))?);
    }
    if let Some(timings) = timings {
        let entries = timings.iter().map(|(k, v)| (k.as_str(), v.as_str()));
        let table = TableTimings::from_str_entries(entries, &compiler.compile_options().dt)
            .map_err(|e| diag_err(&e, source))?;
        compiler = compiler.timings(table);
    }
    compiler.compile(source).map_err(|e| diag_err(&e, source))
}

/// A program given as OpenQASM source text, compiled with `timings` and
/// `dt`, or as bytecode. Returns it with the source text its errors render
/// against (none for bytecode: errors are reported by message).
fn load(
    program: &JsValue,
    timings: Option<&HashMap<String, String>>,
    dt: Option<&str>,
) -> Result<(Program, String), JsValue> {
    if let Some(source) = program.as_string() {
        let module = build_module(&source, timings, dt)?;
        return Ok((module, source));
    }
    let Some(bytes) = program.dyn_ref::<js_sys::Uint8Array>() else {
        let message = "expected a program: OpenQASM source text or bytecode (a Uint8Array)";
        return Err(js_sys::Error::new(message).into());
    };
    if timings.is_some() || dt.is_some() {
        let message = "`timings` and `dt` apply when compiling source; this program is bytecode, compiled already";
        return Err(js_sys::Error::new(message).into());
    }
    let module = Program::from_bytes(&bytes.to_vec())
        .map_err(|e| JsValue::from(js_sys::Error::new(&e.to_string())))?;
    Ok((module, String::new()))
}

/// The result of `compile`.
#[wasm_bindgen(getter_with_clone)]
pub struct CompileResult {
    /// The program as bytecode: `run` and `sample` take it in place of the
    /// source.
    #[wasm_bindgen(readonly)]
    pub bytecode: Vec<u8>,
    /// Textual disassembly of the bytecode.
    #[wasm_bindgen(readonly)]
    pub disassembly: String,
}

/// Compile an OpenQASM 3 program (source text) to bytecode, or disassemble
/// bytecode (a `Uint8Array`). Throws an `OqiError` for an error in the
/// program.
#[wasm_bindgen]
pub fn compile(
    #[wasm_bindgen(unchecked_param_type = "string | Uint8Array")] program: JsValue,
) -> Result<CompileResult, JsValue> {
    let (module, _) = load(&program, None, None)?;
    let bytecode = module
        .to_bytes()
        .map_err(|e| JsValue::from(js_sys::Error::new(&e.to_string())))?;
    Ok(CompileResult {
        bytecode,
        disassembly: module.to_string(),
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum InputValue {
    Bool(bool),
    Number(f64),
    Text(String),
    Array(Vec<InputValue>),
}

impl From<InputValue> for HostValue {
    fn from(value: InputValue) -> Self {
        match value {
            InputValue::Bool(b) => HostValue::Bool(b),
            InputValue::Number(n) => HostValue::Float(n),
            InputValue::Text(s) => HostValue::Text(s),
            InputValue::Array(items) => {
                HostValue::List(items.into_iter().map(HostValue::from).collect())
            }
        }
    }
}

/// The options of `run` and `sample` (see `RunOptions` and `SampleOptions`
/// in [`TYPES`]). One struct serves both; [`Session::new`] rejects unknown
/// fields (serde-wasm-bindgen reads only the fields a struct declares, so
/// `deny_unknown_fields` would never fire) and the field the other call
/// owns.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Options {
    /// Values for the program's `input` declarations, keyed by name.
    #[serde(default)]
    inputs: BTreeMap<String, InputValue>,
    /// Simulator RNG seed (number or bigint).
    #[serde(default)]
    seed: Option<u64>,
    /// Include the final state vector in the result (`run` only).
    #[serde(default)]
    statevector: Option<bool>,
    /// Extern implementations: an object mapping extern name → function.
    /// Captured raw — JS functions can't pass through serde.
    #[serde(default, with = "serde_wasm_bindgen::preserve")]
    externs: JsValue,
    /// Per-operation durations for compile-time `durationof` resolution,
    /// keyed by name (`measure`/`reset` reserved); values are timing
    /// literals ("50ns", "4dt"). Presence (even `{}`) enables the pass,
    /// which also derives durations from the program's defcal bodies.
    #[serde(default)]
    timings: Option<HashMap<String, String>>,
    /// Duration of one `dt` unit, as a timing literal (e.g. "0.5ns").
    #[serde(default)]
    dt: Option<String>,
    /// Which simulator to run on, by the same names as the CLI's
    /// `--backend`: `"scalar"`, `"simd"` (default), `"gpu"`, `"prefer-gpu"`
    /// (WebGPU when available, else `"simd"`), `"auto"`, `"sum"` or
    /// `"mps"`.
    #[serde(default)]
    backend: Option<String>,
    /// Amplitude precision of the CPU state-vector simulators: `"f64"`
    /// (default) or `"f32"`. The GPU simulator is always `f32`.
    #[serde(default)]
    precision: Option<String>,
    /// Maximum stabilizer terms for the `"auto"`/`"sum"` backends' exact
    /// sum-over-Cliffords tier.
    #[serde(default)]
    max_rank: Option<usize>,
    /// Maximum bond dimension of the `"mps"` backend, past which its state is
    /// truncated.
    #[serde(default)]
    max_bond: Option<usize>,
    /// Number of shots (`sample` only): 1 to [`MAX_SHOTS`], default 1024.
    #[serde(default)]
    shots: Option<u32>,
}

/// Every field of [`Options`], as JavaScript spells it.
const OPTION_NAMES: [&str; 11] = [
    "inputs",
    "seed",
    "statevector",
    "externs",
    "timings",
    "dt",
    "backend",
    "precision",
    "maxRank",
    "maxBond",
    "shots",
];

/// Which call the options are for.
#[derive(Clone, Copy, PartialEq)]
enum Call {
    Run,
    Sample,
}

#[derive(Serialize)]
#[serde(untagged)]
enum OutputValue {
    Bool(bool),
    Number(f64),
    Text(String),
}

#[derive(Serialize)]
struct Measurement {
    qubit: u32,
    value: bool,
}

#[derive(Serialize)]
struct OutputEntry {
    name: String,
    value: OutputValue,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SampleOutput {
    shots: u32,
    /// The backend that actually ran (see [`RunOutput::backend`]).
    backend: &'static str,
    /// The amplitude precision that ran: `"f32"` or `"f64"`.
    precision: &'static str,
    /// One histogram per named output variable, in program order.
    histograms: Vec<Histogram>,
}

#[derive(Serialize)]
struct Histogram {
    name: String,
    total: u32,
    /// Distinct observed values and their counts, sorted by value.
    bars: Vec<HistoBar>,
}

#[derive(Serialize)]
struct HistoBar {
    label: String,
    count: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RunOutput {
    measurements: Vec<Measurement>,
    outputs: Vec<OutputEntry>,
    /// The backend that actually ran, by name (differs from the requested
    /// one when `"prefer-gpu"` resolves to `"gpu"` or `"simd"`).
    backend: &'static str,
    /// The amplitude precision that ran: `"f32"` or `"f64"`.
    precision: &'static str,
}

/// The options [`run`] and [`sample`] share, parsed, with the program they
/// run.
struct Session {
    module: Program,
    /// The source text errors render against (empty for bytecode).
    source: String,
    opts: Options,
    backend: BackendSpec,
}

impl Session {
    fn new(program: &JsValue, options: Option<JsValue>, call: Call) -> Result<Session, JsValue> {
        let invalid = |e: String| JsError::new(&format!("invalid options: {e}"));
        // An absent options object still gets every field's default.
        let options = match options {
            Some(options) if !options.is_undefined() && !options.is_null() => options,
            _ => js_sys::Object::new().into(),
        };
        if let Some(object) = options.dyn_ref::<js_sys::Object>() {
            for key in js_sys::Object::keys(object).iter() {
                let key = key.as_string().unwrap_or_default();
                if !OPTION_NAMES.contains(&key.as_str()) {
                    let known = OPTION_NAMES.join(", ");
                    return Err(invalid(format!(
                        "unknown option `{key}` (expected one of {known})"
                    ))
                    .into());
                }
            }
        }
        let opts: Options =
            serde_wasm_bindgen::from_value(options).map_err(|e| invalid(e.to_string()))?;
        match call {
            Call::Run if opts.shots.is_some() => {
                return Err(
                    invalid("`shots` is an option of `sample`; `run` runs once".into()).into(),
                );
            }
            Call::Sample if opts.statevector.is_some() => {
                return Err(invalid(
                    "`statevector` is an option of `run`; `sample` keeps no state vector".into(),
                )
                .into());
            }
            _ => {}
        }
        let (module, source) = load(program, opts.timings.as_ref(), opts.dt.as_deref())?;

        let name = opts.backend.as_deref().unwrap_or("simd");
        let mut backend: BackendSpec = name.parse().map_err(|e| invalid(format!("{e}")))?;
        if let Some(precision) = &opts.precision {
            backend.precision = precision.parse().map_err(|e| invalid(format!("{e}")))?;
        }
        if let Some(max_rank) = opts.max_rank {
            backend.sum_policy.max_rank = max_rank;
        }
        if let Some(max_bond) = opts.max_bond {
            backend.max_bond = max_bond;
        }
        Ok(Session {
            module,
            source,
            opts,
            backend,
        })
    }

    /// A runner for the program with these options and `externs`.
    fn runner(&mut self) -> Result<Runner<'_, JsExterns>, JsValue> {
        let externs = JsExterns::new(&self.opts.externs)?;
        let inputs = std::mem::take(&mut self.opts.inputs)
            .into_iter()
            .map(|(name, value)| (name, HostValue::from(value)));
        Ok(Runner::new(&self.module)
            .backend(self.backend)
            .seed(self.opts.seed.unwrap_or(DEFAULT_SEED))
            .inputs(inputs)
            .externs(externs))
    }
}

fn to_js(value: &impl Serialize) -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(value)
        .map_err(|e| JsError::new(&format!("result serialization failed: {e}")).into())
}

/// Run a program once (source text or bytecode). Its TypeScript declaration,
/// with the options and result types, is in [`TYPES`].
#[wasm_bindgen(skip_typescript)]
pub async fn run(program: JsValue, options: Option<JsValue>) -> Result<JsValue, JsValue> {
    let mut session = Session::new(&program, options, Call::Run)?;
    let statevector = session.opts.statevector.unwrap_or(false);
    let result = session
        .runner()?
        .statevector(statevector)
        .run()
        .await
        .map_err(|e| diag_err(&e, &session.source))?;
    let built = result.backend().copied().unwrap_or(session.backend);

    let output = to_js(&RunOutput {
        measurements: result
            .measurements()
            .iter()
            .map(|&(qubit, value)| Measurement { qubit, value })
            .collect(),
        outputs: result
            .outputs()
            .map(|(name, v)| OutputEntry {
                name: name.to_string(),
                value: js_value(HostValue::from(v), v),
            })
            .collect(),
        backend: built.name(),
        precision: built.precision.as_str(),
    })?;
    // Interleaved `[re0, im0, re1, im1, ...]`, copied out of WebAssembly
    // memory in one go.
    if let Some(amps) = result.statevector() {
        let interleaved: Vec<f64> = amps.iter().flat_map(|c| [c.re, c.im]).collect();
        let array = js_sys::Float64Array::from(&interleaved[..]);
        js_sys::Reflect::set(&output, &"statevector".into(), &array)?;
    }
    Ok(output)
}

/// Run a program for many shots (source text or bytecode) and return a
/// histogram per output. Its TypeScript declaration, with the options and
/// result types, is in [`TYPES`].
#[wasm_bindgen(skip_typescript)]
pub async fn sample(program: JsValue, options: Option<JsValue>) -> Result<JsValue, JsValue> {
    let mut session = Session::new(&program, options, Call::Sample)?;
    let shots = session.opts.shots.unwrap_or(DEFAULT_SHOTS);
    if !(1..=MAX_SHOTS).contains(&shots) {
        let message = format!("`shots` must be between 1 and {MAX_SHOTS}, not {shots}");
        return Err(js_sys::Error::new(&message).into());
    }
    let samples = session
        .runner()?
        .sample(shots)
        .await
        .map_err(|e| diag_err(&e, &session.source))?;

    to_js(&SampleOutput {
        shots,
        backend: samples.backend().name(),
        precision: samples.backend().precision.as_str(),
        histograms: samples
            .histograms()
            .iter()
            .map(|h| Histogram {
                name: h.name().to_string(),
                total: h.total(),
                bars: h
                    .counts()
                    .iter()
                    .map(|(label, count)| HistoBar {
                        label: label.clone(),
                        count: *count,
                    })
                    .collect(),
            })
            .collect(),
    })
}

/// Extern implementations supplied from JS (the `externs` option): name →
/// function.
struct JsExterns {
    fns: HashMap<String, js_sys::Function>,
}

impl JsExterns {
    /// `externs` is the raw option value (undefined/null ⇒ none). Errors if
    /// it isn't an object or any property isn't a function.
    fn new(externs: &JsValue) -> Result<Self, JsError> {
        let mut fns = HashMap::new();
        if !externs.is_undefined() && !externs.is_null() {
            let obj = externs.dyn_ref::<js_sys::Object>().ok_or_else(|| {
                JsError::new(
                    "invalid options: `externs` must be an object mapping extern names to functions",
                )
            })?;
            for entry in js_sys::Object::entries(obj).iter() {
                let entry: js_sys::Array = entry.unchecked_into();
                let name = entry.get(0).as_string().unwrap_or_default();
                let f = entry.get(1).dyn_into::<js_sys::Function>().map_err(|_| {
                    JsError::new(&format!(
                        "invalid options: externs.{name} is not a function"
                    ))
                })?;
                fns.insert(name, f);
            }
        }
        Ok(JsExterns { fns })
    }
}

impl ExternProvider for JsExterns {
    async fn call(
        &mut self,
        name: &str,
        args: &[Value],
        returns: Option<ValueTy>,
    ) -> Result<Option<Value>, ErrorKind> {
        let Some(f) = self.fns.get(name) else {
            return Err(ErrorKind::UnknownExtern(name.to_string()));
        };
        let failed = |message: String| ErrorKind::extern_failed(name, message);
        let js_args = js_sys::Array::new();
        for a in args {
            js_args.push(&match js_value(HostValue::extern_arg(a), a) {
                OutputValue::Bool(b) => JsValue::from_bool(b),
                OutputValue::Number(n) => JsValue::from_f64(n),
                OutputValue::Text(s) => JsValue::from_str(&s),
            });
        }
        let ret = f
            .apply(&JsValue::UNDEFINED, &js_args)
            .map_err(|e| failed(js_error_message(&e)))?;
        // Settle Promise returns before the void check so rejections from
        // void externs still surface.
        let settled = match ret.dyn_into::<js_sys::Promise>() {
            Ok(p) => JsFuture::from(p)
                .await
                .map_err(|e| failed(js_error_message(&e)))?,
            Err(v) => v,
        };
        let Some(ty) = returns else {
            return Ok(None); // void extern: JS return value ignored
        };
        let raw: InputValue = serde_wasm_bindgen::from_value(settled).map_err(|_| {
            failed("returned a value that is not a boolean, number, or string".to_string())
        })?;
        match HostValue::from(raw).coerce_to(ty) {
            Ok(value) => Ok(Some(value)),
            Err(ErrorKind::Type(message)) => Err(failed(format!("returned {message}"))),
            Err(other) => Err(other),
        }
    }
}

/// Best-effort message from a thrown/rejected JS value.
fn js_error_message(v: &JsValue) -> String {
    if let Some(e) = v.dyn_ref::<js_sys::Error>() {
        return String::from(e.message());
    }
    v.as_string().unwrap_or_else(|| format!("{v:?}"))
}

/// A host value as JS sees it: booleans and floats natively, integers
/// natively while a JS `number` represents them exactly, and everything else
/// as text (for values with no host form, `value`'s OpenQASM text).
fn js_value(host: HostValue, value: &Value) -> OutputValue {
    match host {
        HostValue::Bool(b) => OutputValue::Bool(b),
        HostValue::Int(i) if i.unsigned_abs() <= MAX_SAFE_INTEGER => OutputValue::Number(i as f64),
        HostValue::Uint(u) if u <= MAX_SAFE_INTEGER => OutputValue::Number(u as f64),
        HostValue::Float(f) => OutputValue::Number(f),
        HostValue::Text(s) => OutputValue::Text(s),
        _ => OutputValue::Text(value.to_string()),
    }
}
