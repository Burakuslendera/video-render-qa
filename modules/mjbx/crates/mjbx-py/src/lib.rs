//! `mjbx._native`: the numeric half of the Blender bridge and the reference sampler, in process (package D6).
//!
//! The module is a thin shell. The `mjbx-blender` command line is [`mjbx_blender::cli::run`] and the sampler is
//! [`mjbx_sample::sample`]; this crate adds only the Python boundary, so the executable and the extension module
//! run the same code and cannot disagree (`blender/tests/test_extension_d6.py` measures that they do not).
//!
//! Rules of the boundary: a panic never unwinds into Python (it becomes `InternalError`), the GIL is released
//! while Rust computes, every failure is an exception of the `MjbxError` family, and a number that was not
//! measured is `null` in the JSON as everywhere else in `mjbx`.
//!
//! Unsafe code: this crate is `deny(unsafe_code)`; the PyO3 macros expand to unsafe code, so the one module
//! [`boundary`] that holds them is allowed, and nothing else in the crate is.

pub use pure::{SampleFailure, sample_text};

/// The Python-free half: text in, text out. Everything here is checked by `cargo test`.
mod pure {
    use mjbx_sample::SampleRequest;

    /// Why `sample_text` gave no result.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum SampleFailure {
        /// The request text is not a `SampleRequest` (not JSON, an unknown field, a wrong shape).
        Schema(String),
        /// The sampler refused the request.
        Sampler(String),
        /// The sampler panicked or could not serialise its result: a bug, never a user error.
        Internal(String),
    }

    /// One `SampleRequest` (JSON) in, the `Sampled` result (JSON, the bytes `mjbx sample` writes) out.
    ///
    /// # Errors
    /// [`SampleFailure`] when the request does not parse, the sampler refuses it, or the sampler panics.
    pub fn sample_text(request: &str) -> Result<String, SampleFailure> {
        let req: SampleRequest = serde_json::from_str(request)
            .map_err(|e| SampleFailure::Schema(format!("request is not a SampleRequest: {e}")))?;
        let run = std::panic::catch_unwind(|| mjbx_sample::sample(&req));
        let out = match run {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return Err(SampleFailure::Sampler(format!("sampler error: {e}"))),
            Err(_) => return Err(SampleFailure::Internal("the sampler panicked".into())),
        };
        serde_json::to_string(&out).map_err(|e| SampleFailure::Internal(format!("cannot serialise the result: {e}")))
    }
}

/// The PyO3 boundary: the only code of the crate that may be unsafe (the macros expand to it).
#[allow(unsafe_code)]
mod boundary {
    use pyo3::create_exception;
    use pyo3::exceptions::PyException;
    use pyo3::prelude::*;

    use crate::pure::{SampleFailure, sample_text};

    create_exception!(_native, MjbxError, PyException, "Base class of every error of mjbx._native.");
    create_exception!(_native, SchemaError, MjbxError, "The input text is not the document the call expects.");
    create_exception!(_native, SamplerError, MjbxError, "The sampler refused the request.");
    create_exception!(
        _native,
        InternalError,
        MjbxError,
        "A bug: a panic or an impossible state, caught at the boundary."
    );

    /// `blender_run(args)`: run one `mjbx-blender` command in process; returns `(exit_code, stdout, stderr)`.
    /// The exit code is the one the executable would have returned; the caller decides what a code means.
    #[pyfunction]
    fn blender_run(py: Python<'_>, args: Vec<String>) -> (u8, String, String) {
        let out = py.detach(|| mjbx_blender::cli::run(&args));
        (out.code, out.stdout, out.stderr)
    }

    /// `sample_json(request)`: the reference sampler; `request` and the result are the JSON of `mjbx sample`.
    #[pyfunction]
    fn sample_json(py: Python<'_>, request: &str) -> PyResult<String> {
        let request = request.to_owned();
        py.detach(|| sample_text(&request)).map_err(|f| match f {
            SampleFailure::Schema(m) => SchemaError::new_err(m),
            SampleFailure::Sampler(m) => SamplerError::new_err(m),
            SampleFailure::Internal(m) => InternalError::new_err(m),
        })
    }

    /// `_selftest_panic()`: panics inside the boundary guard to prove that a panic is `InternalError`, never an
    /// aborted interpreter. Used by the tests only.
    #[pyfunction]
    fn _selftest_panic(py: Python<'_>) -> PyResult<()> {
        let r = py.detach(|| std::panic::catch_unwind(|| -> () { panic!("selftest-panic") }));
        match r {
            Ok(()) => Ok(()),
            Err(_) => Err(InternalError::new_err("internal error: a panic was caught at the boundary")),
        }
    }

    /// The module `mjbx._native`.
    #[pymodule(name = "_native")]
    fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("MjbxError", m.py().get_type::<MjbxError>())?;
        m.add("SchemaError", m.py().get_type::<SchemaError>())?;
        m.add("SamplerError", m.py().get_type::<SamplerError>())?;
        m.add("InternalError", m.py().get_type::<InternalError>())?;
        m.add_function(wrap_pyfunction!(blender_run, m)?)?;
        m.add_function(wrap_pyfunction!(sample_json, m)?)?;
        m.add_function(wrap_pyfunction!(_selftest_panic, m)?)?;
        Ok(())
    }
}
