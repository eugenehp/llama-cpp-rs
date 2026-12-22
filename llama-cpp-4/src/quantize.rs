//! Quantization types and parameters for converting models to lower-bit precisions.
//!
//! # Quick start
//!
//! ```no_run
//! use llama_cpp_4::quantize::{LlamaFtype, QuantizeParams};
//!
//! let params = QuantizeParams::new(LlamaFtype::MostlyQ4KM)
//!     .with_nthread(8)
//!     .with_quantize_output_tensor(true);
//!
//! llama_cpp_4::model_quantize("model-f16.gguf", "model-q4km.gguf", &params).unwrap();
//! ```
//!
//! # `TurboQuant` – attention rotation (PR #21038)
//!
//! llama.cpp applies a Hadamard rotation to Q/K/V tensors before writing them into the KV cache.
//! This significantly improves KV-cache quantization quality at near-zero cost, and is enabled by
//! default for every model whose head dimension is a power of two.  You can opt out per-context
//! with [`LlamaContextParams::with_attn_rot_disabled`] or globally with
//! [`set_attn_rot_disabled`].
//!
//! [`LlamaContextParams::with_attn_rot_disabled`]: crate::context::params::LlamaContextParams::with_attn_rot_disabled

use std::ffi::{CString, NulError};
use std::ptr::{null, null_mut};

// ─────────────────────────────────────────────────────────────────────────────
// LlamaFtype
// ─────────────────────────────────────────────────────────────────────────────

/// The quantization type used for the bulk of a model file (maps to `llama_ftype`).
///
/// Pass one of these variants to [`QuantizeParams::new`] to choose the target precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum LlamaFtype {
    /// All tensors stored as full F32 (very large, for reference only)
    AllF32 = 0,
    /// F16 – 14 GB @ 7B, +0.0020 ppl vs Mistral-7B
    MostlyF16 = 1,
    /// `Q4_0` – 4.34 GB @ 8B, +0.4685 ppl
    MostlyQ4_0 = 2,
    /// `Q4_1` – 4.78 GB @ 8B, +0.4511 ppl
    MostlyQ4_1 = 3,
    /// `Q8_0` – 7.96 GB @ 8B, +0.0026 ppl
    MostlyQ8_0 = 7,
    /// `Q5_0` – 5.21 GB @ 8B, +0.1316 ppl
    MostlyQ5_0 = 8,
    /// `Q5_1` – 5.65 GB @ 8B, +0.1062 ppl
    MostlyQ5_1 = 9,
    /// `Q2_K` – 2.96 GB @ 8B, +3.5199 ppl
    MostlyQ2K = 10,
    /// `Q3_K` small – 3.41 GB @ 8B, +1.6321 ppl
    MostlyQ3KS = 11,
    /// `Q3_K` medium – 3.74 GB @ 8B, +0.6569 ppl
    MostlyQ3KM = 12,
    /// `Q3_K` large – 4.03 GB @ 8B, +0.5562 ppl
    MostlyQ3KL = 13,
    /// `Q4_K` small – 4.37 GB @ 8B, +0.2689 ppl
    MostlyQ4KS = 14,
    /// `Q4_K` medium – 4.58 GB @ 8B, +0.1754 ppl  *(recommended default)*
    MostlyQ4KM = 15,
    /// `Q5_K` small – 5.21 GB @ 8B, +0.1049 ppl
    MostlyQ5KS = 16,
    /// `Q5_K` medium – 5.33 GB @ 8B, +0.0569 ppl
    MostlyQ5KM = 17,
    /// `Q6_K` – 6.14 GB @ 8B, +0.0217 ppl
    MostlyQ6K = 18,
    /// `IQ2_XXS` – 2.06 bpw
    MostlyIQ2XXS = 19,
    /// `IQ2_XS` – 2.31 bpw
    MostlyIQ2XS = 20,
    /// `Q2_K` small
    MostlyQ2KS = 21,
    /// `IQ3_XS` – 3.3 bpw
    MostlyIQ3XS = 22,
    /// `IQ3_XXS` – 3.06 bpw
    MostlyIQ3XXS = 23,
    /// `IQ1_S` – 1.56 bpw (extremely small, high loss)
    MostlyIQ1S = 24,
    /// `IQ4_NL` – 4.50 bpw non-linear
    MostlyIQ4NL = 25,
    /// `IQ3_S` – 3.44 bpw
    MostlyIQ3S = 26,
    /// `IQ3_M` – 3.66 bpw
    MostlyIQ3M = 27,
    /// `IQ2_S` – 2.5 bpw
    MostlyIQ2S = 28,
    /// `IQ2_M` – 2.7 bpw
    MostlyIQ2M = 29,
    /// `IQ4_XS` – 4.25 bpw non-linear
    MostlyIQ4XS = 30,
    /// `IQ1_M` – 1.75 bpw
    MostlyIQ1M = 31,
    /// BF16 – 14 GB @ 7B, −0.0050 ppl vs Mistral-7B
    MostlyBF16 = 32,
    /// `TQ1_0` – 1.69 bpw ternary
    MostlyTQ1_0 = 36,
    /// `TQ2_0` – 2.06 bpw ternary
    MostlyTQ2_0 = 37,
    /// MXFP4 (`MoE` layers)
    MostlyMXFP4Moe = 38,
    /// NVFP4
    MostlyNVFP4 = 39,
    /// `Q1_0` – 1.5 bpw binary (block size 32)
    MostlyQ1_0 = 40,
    /// `Q2_0` – 2 bpw binary
    //
    // 41 was `Q1_0_g128` behind the `q1` feature, from this crate's own
    // quantization patch. Upstream uses 41 for `Q2_0`, and never had a
    // `Q1_0_g128`, so the old variant named a type that does not exist while
    // sitting on a value that means something else.
    MostlyQ2_0 = 41,
    /// `F8_E4M3` – 8-bit float (except 1d tensors)
    MostlyF8E4M3 = 42,
}

impl LlamaFtype {
    /// Short name suitable for filenames (e.g. `"Q4_K_M"`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::AllF32 => "F32",
            Self::MostlyF16 => "F16",
            Self::MostlyQ4_0 => "Q4_0",
            Self::MostlyQ4_1 => "Q4_1",
            Self::MostlyQ8_0 => "Q8_0",
            Self::MostlyQ5_0 => "Q5_0",
            Self::MostlyQ5_1 => "Q5_1",
            Self::MostlyQ2K => "Q2_K",
            Self::MostlyQ3KS => "Q3_K_S",
            Self::MostlyQ3KM => "Q3_K_M",
            Self::MostlyQ3KL => "Q3_K_L",
            Self::MostlyQ4KS => "Q4_K_S",
            Self::MostlyQ4KM => "Q4_K_M",
            Self::MostlyQ5KS => "Q5_K_S",
            Self::MostlyQ5KM => "Q5_K_M",
            Self::MostlyQ6K => "Q6_K",
            Self::MostlyIQ2XXS => "IQ2_XXS",
            Self::MostlyIQ2XS => "IQ2_XS",
            Self::MostlyQ2KS => "Q2_K_S",
            Self::MostlyIQ3XS => "IQ3_XS",
            Self::MostlyIQ3XXS => "IQ3_XXS",
            Self::MostlyIQ1S => "IQ1_S",
            Self::MostlyIQ4NL => "IQ4_NL",
            Self::MostlyIQ3S => "IQ3_S",
            Self::MostlyIQ3M => "IQ3_M",
            Self::MostlyIQ2S => "IQ2_S",
            Self::MostlyIQ2M => "IQ2_M",
            Self::MostlyIQ4XS => "IQ4_XS",
            Self::MostlyIQ1M => "IQ1_M",
            Self::MostlyBF16 => "BF16",
            Self::MostlyTQ1_0 => "TQ1_0",
            Self::MostlyTQ2_0 => "TQ2_0",
            Self::MostlyMXFP4Moe => "MXFP4_MOE",
            Self::MostlyNVFP4 => "NVFP4",
            Self::MostlyQ1_0 => "Q1_0",
            Self::MostlyQ2_0 => "Q2_0",
            Self::MostlyF8E4M3 => "F8_E4M3",
        }
    }

    /// Human-readable description with approximate size and PPL delta.
    #[must_use]
    pub fn description(self) -> &'static str {
        match self {
            Self::AllF32 => "26.00 GB @ 7B — full precision reference",
            Self::MostlyF16 => "14.00 GB @ 7B — +0.0020 ppl vs Mistral-7B",
            Self::MostlyBF16 => "14.00 GB @ 7B — -0.0050 ppl vs Mistral-7B",
            Self::MostlyQ8_0 => " 7.96 GB @ 8B — +0.0026 ppl",
            Self::MostlyQ6K => " 6.14 GB @ 8B — +0.0217 ppl",
            Self::MostlyQ5KM => " 5.33 GB @ 8B — +0.0569 ppl",
            Self::MostlyQ5KS => " 5.21 GB @ 8B — +0.1049 ppl",
            Self::MostlyQ5_1 => " 5.65 GB @ 8B — +0.1062 ppl",
            Self::MostlyQ5_0 => " 5.21 GB @ 8B — +0.1316 ppl",
            Self::MostlyQ4KM => " 4.58 GB @ 8B — +0.1754 ppl  [recommended]",
            Self::MostlyQ4KS => " 4.37 GB @ 8B — +0.2689 ppl",
            Self::MostlyQ4_1 => " 4.78 GB @ 8B — +0.4511 ppl",
            Self::MostlyQ4_0 => " 4.34 GB @ 8B — +0.4685 ppl",
            Self::MostlyQ3KL => " 4.03 GB @ 8B — +0.5562 ppl",
            Self::MostlyQ3KM => " 3.74 GB @ 8B — +0.6569 ppl",
            Self::MostlyQ3KS => " 3.41 GB @ 8B — +1.6321 ppl",
            Self::MostlyQ2KS => " 2.96 GB @ 8B — +3.1836 ppl",
            Self::MostlyQ2K => " 2.96 GB @ 8B — +3.5199 ppl",
            Self::MostlyIQ4XS => " 4.25 bpw non-linear",
            Self::MostlyIQ4NL => " 4.50 bpw non-linear",
            Self::MostlyIQ3S => " 3.44 bpw",
            Self::MostlyIQ3M => " 3.66 bpw",
            Self::MostlyIQ3XS => " 3.3 bpw",
            Self::MostlyIQ3XXS => " 3.06 bpw",
            Self::MostlyIQ2M => " 2.7 bpw",
            Self::MostlyIQ2S => " 2.5 bpw",
            Self::MostlyIQ2XS => " 2.31 bpw",
            Self::MostlyIQ2XXS => " 2.06 bpw",
            Self::MostlyIQ1M => " 1.75 bpw — extreme compression",
            Self::MostlyIQ1S => " 1.56 bpw — extreme compression",
            Self::MostlyTQ1_0 => " 1.69 bpw ternary",
            Self::MostlyTQ2_0 => " 2.06 bpw ternary",
            Self::MostlyMXFP4Moe => "MXFP4 MoE layers",
            Self::MostlyNVFP4 => "NVFP4",
            Self::MostlyQ1_0 => " 1.50 bpw — binary Q1_0 (block 32)",
            Self::MostlyQ2_0 => " 2.00 bpw — binary Q2_0",
            Self::MostlyF8E4M3 => " 8.00 bpw — float8 e4m3",
        }
    }

    /// Look up a variant by its short name (case-insensitive).
    ///
    /// ```
    /// use llama_cpp_4::quantize::LlamaFtype;
    /// assert_eq!(LlamaFtype::from_name("Q4_K_M"), Some(LlamaFtype::MostlyQ4KM));
    /// assert_eq!(LlamaFtype::from_name("q4_k_m"), Some(LlamaFtype::MostlyQ4KM));
    /// assert_eq!(LlamaFtype::from_name("bogus"), None);
    /// ```
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let upper = name.to_uppercase();
        match upper.as_str() {
            "F32" => Some(Self::AllF32),
            "F16" => Some(Self::MostlyF16),
            "BF16" => Some(Self::MostlyBF16),
            "Q4_0" => Some(Self::MostlyQ4_0),
            "Q4_1" => Some(Self::MostlyQ4_1),
            "Q8_0" => Some(Self::MostlyQ8_0),
            "Q5_0" => Some(Self::MostlyQ5_0),
            "Q5_1" => Some(Self::MostlyQ5_1),
            "Q2_K" => Some(Self::MostlyQ2K),
            "Q2_K_S" => Some(Self::MostlyQ2KS),
            "Q3_K_S" => Some(Self::MostlyQ3KS),
            "Q3_K_M" => Some(Self::MostlyQ3KM),
            "Q3_K_L" => Some(Self::MostlyQ3KL),
            "Q4_K_S" => Some(Self::MostlyQ4KS),
            "Q4_K_M" => Some(Self::MostlyQ4KM),
            "Q5_K_S" => Some(Self::MostlyQ5KS),
            "Q5_K_M" => Some(Self::MostlyQ5KM),
            "Q6_K" => Some(Self::MostlyQ6K),
            "IQ1_S" => Some(Self::MostlyIQ1S),
            "IQ1_M" => Some(Self::MostlyIQ1M),
            "IQ2_XXS" => Some(Self::MostlyIQ2XXS),
            "IQ2_XS" => Some(Self::MostlyIQ2XS),
            "IQ2_S" => Some(Self::MostlyIQ2S),
            "IQ2_M" => Some(Self::MostlyIQ2M),
            "IQ3_XXS" => Some(Self::MostlyIQ3XXS),
            "IQ3_XS" => Some(Self::MostlyIQ3XS),
            "IQ3_S" => Some(Self::MostlyIQ3S),
            "IQ3_M" => Some(Self::MostlyIQ3M),
            "IQ4_NL" => Some(Self::MostlyIQ4NL),
            "IQ4_XS" => Some(Self::MostlyIQ4XS),
            "TQ1_0" => Some(Self::MostlyTQ1_0),
            "TQ2_0" => Some(Self::MostlyTQ2_0),
            "MXFP4_MOE" => Some(Self::MostlyMXFP4Moe),
            "NVFP4" => Some(Self::MostlyNVFP4),
            "Q1_0" => Some(Self::MostlyQ1_0),
            "Q2_0" => Some(Self::MostlyQ2_0),
            "F8_E4M3" => Some(Self::MostlyF8E4M3),
            _ => None,
        }
    }

    /// llama.cpp's own display name for this type, e.g. `"Q4_K - Medium"`.
    ///
    /// Where [`Self::name`] is a terse filename-safe token (`"Q4_K_M"`) kept in
    /// a table in this crate, this asks llama.cpp, so it cannot drift from
    /// upstream. Wraps `llama_ftype_name`.
    ///
    /// # Errors
    ///
    /// Returns [`FtypeNameError`] if llama.cpp returns null or non-UTF-8.
    pub fn upstream_name(self) -> Result<&'static str, FtypeNameError> {
        // SAFETY: the arguments are either scalars or pointers that outlive the call, and
        // the library owns whatever it returns.
        let ptr = unsafe { llama_cpp_sys_4::llama_ftype_name(self.into()) };
        if ptr.is_null() {
            return Err(FtypeNameError::Unnamed(self));
        }
        // SAFETY: llama.cpp returns a pointer to a string literal with static
        // storage duration, so `'static` is sound here.
        unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .map_err(FtypeNameError::Utf8)
    }

    /// The `ggml` storage type most tensors get under this ftype.
    ///
    /// This is the *default*; the k-quant mixes deliberately store some tensors
    /// (attention, output) at higher precision, so an individual tensor may not
    /// use it. Wraps `llama_ftype_get_default_type`.
    ///
    /// Returns `None` for a `ggml` type this crate's [`GgmlType`] does not know.
    #[must_use]
    pub fn default_ggml_type(self) -> Option<GgmlType> {
        // SAFETY: the arguments are either scalars or pointers that outlive the call, and
        // the library owns whatever it returns.
        let raw = unsafe { llama_cpp_sys_4::llama_ftype_get_default_type(self.into()) };
        GgmlType::try_from(raw).ok()
    }

    /// All available types, ordered roughly from largest to smallest.
    #[must_use]
    pub fn all() -> &'static [Self] {
        &[
            Self::AllF32,
            Self::MostlyF16,
            Self::MostlyBF16,
            Self::MostlyQ8_0,
            Self::MostlyQ6K,
            Self::MostlyQ5KM,
            Self::MostlyQ5KS,
            Self::MostlyQ5_1,
            Self::MostlyQ5_0,
            Self::MostlyQ4KM,
            Self::MostlyQ4KS,
            Self::MostlyQ4_1,
            Self::MostlyQ4_0,
            Self::MostlyQ3KL,
            Self::MostlyQ3KM,
            Self::MostlyQ3KS,
            Self::MostlyQ2KS,
            Self::MostlyQ2K,
            Self::MostlyIQ4XS,
            Self::MostlyIQ4NL,
            Self::MostlyIQ3S,
            Self::MostlyIQ3M,
            Self::MostlyIQ3XS,
            Self::MostlyIQ3XXS,
            Self::MostlyIQ2M,
            Self::MostlyIQ2S,
            Self::MostlyIQ2XS,
            Self::MostlyIQ2XXS,
            Self::MostlyIQ1M,
            Self::MostlyIQ1S,
            Self::MostlyTQ1_0,
            Self::MostlyTQ2_0,
            Self::MostlyMXFP4Moe,
            Self::MostlyNVFP4,
            Self::MostlyQ1_0,
            Self::MostlyQ2_0,
            Self::MostlyF8E4M3,
        ]
    }
}

/// Failure reading llama.cpp's display name for an [`LlamaFtype`].
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum FtypeNameError {
    /// llama.cpp returned null for this type.
    #[error("llama.cpp has no name for ftype {0:?}")]
    Unnamed(LlamaFtype),
    /// The returned bytes were not valid UTF-8.
    #[error(transparent)]
    Utf8(#[from] std::str::Utf8Error),
}

impl From<LlamaFtype> for llama_cpp_sys_4::llama_ftype {
    fn from(t: LlamaFtype) -> Self {
        t as llama_cpp_sys_4::llama_ftype
    }
}

impl TryFrom<llama_cpp_sys_4::llama_ftype> for LlamaFtype {
    type Error = llama_cpp_sys_4::llama_ftype;

    /// Fails on a discriminant this build does not know — `LLAMA_FTYPE_GUESSED`
    /// (1024, "the file did not say"), a `q1` type without that feature, or a
    /// type upstream added since this release. The raw value is returned so the
    /// caller can report it.
    fn try_from(raw: llama_cpp_sys_4::llama_ftype) -> Result<Self, Self::Error> {
        Self::all()
            .iter()
            .copied()
            .find(|t| llama_cpp_sys_4::llama_ftype::from(*t) == raw)
            .ok_or(raw)
    }
}

impl std::fmt::Display for LlamaFtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GgmlType
// ─────────────────────────────────────────────────────────────────────────────

/// GGML tensor storage type (maps to `ggml_type`).
///
/// Used to set [`QuantizeParams::output_tensor_type`] and
/// [`QuantizeParams::token_embedding_type`], and for per-tensor type overrides
/// in [`TensorTypeOverride`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    /// NVFP4 (4 blocks, E4M3 scale).
    NVFP4 = 40,
    /// `Q1_0` — 1.5 bpw binary.
    //
    // These values used to be shuffled by the `q1` feature, which encoded the
    // numbering of this crate's own `0001-q1-quantization.patch`: NVFP4 moved
    // to 42 so Q1_0 could take 40 and a `Q1_0_G128` take 41. Q1_0 has since
    // landed upstream at 41 — with Q2_0 at 42 and NVFP4 staying at 40 — and the
    // patch is gone, so the feature was renumbering three variants away from
    // what llama.cpp actually uses. Upstream's numbering is the only numbering.
    Q1_0 = 41,
    /// `Q2_0` — 2 bpw binary.
    Q2_0 = 42,
    /// `F8_E4M3` — 8-bit float, 4-bit exponent, 3-bit mantissa.
    F8E4M3 = 43,
}

impl From<GgmlType> for llama_cpp_sys_4::ggml_type {
    fn from(t: GgmlType) -> Self {
        t as llama_cpp_sys_4::ggml_type
    }
}

impl TryFrom<llama_cpp_sys_4::ggml_type> for GgmlType {
    type Error = llama_cpp_sys_4::ggml_type;
    fn try_from(v: llama_cpp_sys_4::ggml_type) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::IQ2XXS),
            17 => Ok(Self::IQ2XS),
            18 => Ok(Self::IQ3XXS),
            19 => Ok(Self::IQ1S),
            20 => Ok(Self::IQ4NL),
            21 => Ok(Self::IQ3S),
            22 => Ok(Self::IQ2S),
            23 => Ok(Self::IQ4XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            39 => Ok(Self::MXFP4),
            40 => Ok(Self::NVFP4),
            41 => Ok(Self::Q1_0),
            42 => Ok(Self::Q2_0),
            43 => Ok(Self::F8E4M3),
            _ => Err(v),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ImatrixEntry / Imatrix
// ─────────────────────────────────────────────────────────────────────────────

/// A single per-tensor importance matrix entry, as loaded from a `.imatrix` file.
///
/// Each entry contains activation statistics for one model tensor collected from
/// a calibration dataset. When supplied to [`QuantizeParams::with_imatrix`] these
/// statistics guide the quantizer to allocate more precision to weights that
/// matter most.
#[derive(Debug, Clone)]
pub struct ImatrixEntry {
    name: CString,
    data: Vec<f32>,
}

impl ImatrixEntry {
    /// Create a new entry from a tensor name and its importance scores.
    ///
    /// # Errors
    ///
    /// Returns [`NulError`] if `name` contains an interior null byte.
    pub fn new(name: impl Into<Vec<u8>>, data: Vec<f32>) -> Result<Self, NulError> {
        Ok(Self {
            name: CString::new(name)?,
            data,
        })
    }

    /// Tensor name.
    #[must_use]
    pub fn name_str(&self) -> &str {
        self.name.to_str().unwrap_or("")
    }

    /// Number of importance values.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the data slice is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// A collection of importance matrix entries (one per quantized tensor).
///
/// Build one by pushing [`ImatrixEntry`] values, then pass it to
/// [`QuantizeParams::with_imatrix`].
#[derive(Debug, Clone, Default)]
pub struct Imatrix {
    entries: Vec<ImatrixEntry>,
}

impl Imatrix {
    /// Create an empty imatrix.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an entry.
    pub fn push(&mut self, entry: ImatrixEntry) {
        self.entries.push(entry);
    }

    /// Number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries have been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TensorTypeOverride
// ─────────────────────────────────────────────────────────────────────────────

/// Override the quantization type of every tensor whose name matches a glob `pattern`.
///
/// The pattern syntax is the same as used by the `--tensor-type` flag in
/// `llama-quantize`, e.g. `"attn.*"` or `"blk.0.*"`.
///
/// # Example
///
/// ```
/// use llama_cpp_4::quantize::{GgmlType, TensorTypeOverride};
///
/// // Keep the output projection in F16:
/// let ov = TensorTypeOverride::new("output", GgmlType::F16).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct TensorTypeOverride {
    pattern: CString,
    ty: GgmlType,
}

impl TensorTypeOverride {
    /// Create a new override.
    ///
    /// # Errors
    ///
    /// Returns [`NulError`] if `pattern` contains an interior null byte.
    pub fn new(pattern: impl Into<Vec<u8>>, ty: GgmlType) -> Result<Self, NulError> {
        Ok(Self {
            pattern: CString::new(pattern)?,
            ty,
        })
    }

    /// The glob pattern that selects tensors.
    #[must_use]
    pub fn pattern_str(&self) -> &str {
        self.pattern.to_str().unwrap_or("")
    }

    /// The type to assign to matching tensors.
    #[must_use]
    pub fn ty(&self) -> GgmlType {
        self.ty
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// KvOverrideValue / KvOverride
// ─────────────────────────────────────────────────────────────────────────────

/// A value in a GGUF key-value metadata override.
#[derive(Debug, Clone, PartialEq)]
pub enum KvOverrideValue {
    /// 64-bit integer
    Int(i64),
    /// 64-bit float
    Float(f64),
    /// Boolean
    Bool(bool),
    /// Fixed-length string (up to 127 bytes + NUL)
    Str([std::os::raw::c_char; 128]),
}

/// A single GGUF metadata key-value override.
///
/// These are written into the output file's metadata when quantizing.
#[derive(Debug, Clone)]
pub struct KvOverride {
    key: CString,
    /// The value for this override.
    pub value: KvOverrideValue,
}

impl KvOverride {
    /// Create a new override.
    ///
    /// # Errors
    ///
    /// Returns [`NulError`] if `key` contains an interior null byte.
    pub fn new(key: impl Into<Vec<u8>>, value: KvOverrideValue) -> Result<Self, NulError> {
        Ok(Self {
            key: CString::new(key)?,
            value,
        })
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// QuantTarget
// ─────────────────────────────────────────────────────────────────────────────

/// A budget for automatic quantization-type selection.
///
/// Instead of one [`LlamaFtype`] mix, llama.cpp picks a type per tensor to hit
/// the budget at the lowest estimated error. Pass it with
/// [`QuantizeParams::with_target`]; an imatrix is required.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantTarget(QuantTargetKind);

#[derive(Debug, Clone, Copy, PartialEq)]
enum QuantTargetKind {
    Bpw(f32),
    SizeBytes(i64),
}

impl QuantTarget {
    /// Target an average of `bpw` bits per weight; `0.0` asks for the smallest
    /// possible model.
    ///
    /// `None` unless `bpw` is in `0.0..=16.0`, the range llama.cpp accepts.
    #[must_use]
    pub fn bpw(bpw: f32) -> Option<Self> {
        (0.0..=16.0)
            .contains(&bpw)
            .then_some(Self(QuantTargetKind::Bpw(bpw)))
    }

    /// Target an output file of `bytes` bytes; `0` asks for the smallest
    /// possible model.
    ///
    /// `None` if `bytes` does not fit llama.cpp's signed 64-bit field.
    #[must_use]
    pub fn size_bytes(bytes: u64) -> Option<Self> {
        i64::try_from(bytes)
            .ok()
            .map(|b| Self(QuantTargetKind::SizeBytes(b)))
    }

    /// `(target_bpw, target_size)` as llama.cpp takes them, `-1` meaning unset.
    fn as_raw(target: Option<Self>) -> (f32, i64) {
        match target {
            None => (-1.0, -1),
            Some(Self(QuantTargetKind::Bpw(bpw))) => (bpw, -1),
            Some(Self(QuantTargetKind::SizeBytes(bytes))) => (-1.0, bytes),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// QuantizeParams
// ─────────────────────────────────────────────────────────────────────────────

/// Parameters for quantizing a model.
///
/// Create with [`QuantizeParams::new`] and chain `with_*` builder methods to
/// configure, then pass a reference to [`crate::model_quantize`].
///
/// # Example
///
/// ```no_run
/// use llama_cpp_4::quantize::{GgmlType, LlamaFtype, QuantizeParams, TensorTypeOverride};
///
/// let ov = TensorTypeOverride::new("output", GgmlType::F16).unwrap();
///
/// let params = QuantizeParams::new(LlamaFtype::MostlyQ4KM)
///     .with_nthread(8)
///     .with_allow_requantize(false)
///     .with_quantize_output_tensor(true)
///     .with_pure(false)
///     .with_tensor_type_override(ov);
///
/// llama_cpp_4::model_quantize("in.gguf", "out.gguf", &params).unwrap();
/// ```
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct QuantizeParams {
    /// Number of threads (0 = auto-detect).
    pub nthread: i32,
    /// Target quantization type.
    pub ftype: LlamaFtype,
    /// Force this storage type for the output/lm-head tensor (`None` = use ftype default).
    pub output_tensor_type: Option<GgmlType>,
    /// Force this storage type for the token-embedding tensor (`None` = use ftype default).
    pub token_embedding_type: Option<GgmlType>,
    /// Allow re-quantizing tensors that are already quantized.
    pub allow_requantize: bool,
    /// Quantize the output/lm-head weight tensor.
    pub quantize_output_tensor: bool,
    /// Copy all tensors without quantizing (ignores `ftype`).
    pub only_copy: bool,
    /// Quantize every tensor to the same type (no mixed k-quant strategy).
    pub pure: bool,
    /// Keep the same number of shards as the input (for split models).
    pub keep_split: bool,
    /// Estimate output size without writing anything to disk.
    pub dry_run: bool,
    /// Cap, in bytes, on the tensor rows held in memory at once (`0` = the
    /// upstream default of 8 GiB). Lower it to quantize a model larger than
    /// available RAM at the cost of more I/O.
    pub max_buf_size: usize,

    imatrix: Vec<ImatrixEntry>,
    kv_overrides: Vec<KvOverride>,
    tt_overrides: Vec<TensorTypeOverride>,
    prune_layers: Vec<i32>,
    target: Option<QuantTarget>,
    target_exclude: Vec<GgmlType>,
    state_file: Option<CString>,
}

impl QuantizeParams {
    /// Create a new params set targeting `ftype`.
    ///
    /// All other options are set to the same defaults as
    /// `llama_model_quantize_default_params()`.
    #[must_use]
    pub fn new(ftype: LlamaFtype) -> Self {
        // Read the C defaults so we match them exactly.
        // SAFETY: the arguments are either scalars or pointers that outlive the call, and
        // the library owns whatever it returns.
        let d = unsafe { llama_cpp_sys_4::llama_model_quantize_default_params() };
        Self {
            nthread: d.nthread,
            ftype,
            output_tensor_type: GgmlType::try_from(d.output_tensor_type).ok(),
            token_embedding_type: GgmlType::try_from(d.token_embedding_type).ok(),
            allow_requantize: d.allow_requantize,
            quantize_output_tensor: d.quantize_output_tensor,
            only_copy: d.only_copy,
            pure: d.pure_,
            keep_split: d.keep_split,
            dry_run: d.dry_run,
            max_buf_size: d.max_buf_size,
            imatrix: Vec::new(),
            kv_overrides: Vec::new(),
            tt_overrides: Vec::new(),
            prune_layers: Vec::new(),
            target: None,
            target_exclude: Vec::new(),
            state_file: None,
        }
    }

    /// Set the number of quantization threads (`0` = auto).
    #[must_use]
    pub fn with_nthread(mut self, n: i32) -> Self {
        self.nthread = n;
        self
    }

    /// Override the output-tensor storage type.
    #[must_use]
    pub fn with_output_tensor_type(mut self, ty: GgmlType) -> Self {
        self.output_tensor_type = Some(ty);
        self
    }

    /// Override the token-embedding storage type.
    #[must_use]
    pub fn with_token_embedding_type(mut self, ty: GgmlType) -> Self {
        self.token_embedding_type = Some(ty);
        self
    }

    /// Allow (or disallow) re-quantizing already-quantized tensors.
    #[must_use]
    pub fn with_allow_requantize(mut self, v: bool) -> Self {
        self.allow_requantize = v;
        self
    }

    /// Quantize the output/lm-head weight (`true` by default).
    #[must_use]
    pub fn with_quantize_output_tensor(mut self, v: bool) -> Self {
        self.quantize_output_tensor = v;
        self
    }

    /// When `true`, only copy tensors verbatim (no quantization at all).
    #[must_use]
    pub fn with_only_copy(mut self, v: bool) -> Self {
        self.only_copy = v;
        self
    }

    /// When `true`, quantize all tensors to the same type (no mixed k-quant strategy).
    #[must_use]
    pub fn with_pure(mut self, v: bool) -> Self {
        self.pure = v;
        self
    }

    /// Preserve the number of shards when quantizing a split model.
    #[must_use]
    pub fn with_keep_split(mut self, v: bool) -> Self {
        self.keep_split = v;
        self
    }

    /// Only estimate the output size; do not write anything to disk.
    #[must_use]
    pub fn with_dry_run(mut self, v: bool) -> Self {
        self.dry_run = v;
        self
    }

    /// Cap the bytes of tensor rows kept in memory at once (`0` = upstream
    /// default, 8 GiB).
    #[must_use]
    pub fn with_max_buf_size(mut self, bytes: usize) -> Self {
        self.max_buf_size = bytes;
        self
    }

    /// Supply importance matrix data to improve quantization quality.
    ///
    /// The imatrix is generated by the `imatrix` tool (or the `imatrix` example
    /// in this crate) and contains per-tensor activation statistics collected
    /// from a calibration dataset.
    #[must_use]
    pub fn with_imatrix(mut self, imatrix: Imatrix) -> Self {
        self.imatrix = imatrix.entries;
        self
    }

    /// Append a single imatrix entry.
    #[must_use]
    pub fn with_imatrix_entry(mut self, entry: ImatrixEntry) -> Self {
        self.imatrix.push(entry);
        self
    }

    /// Add (or replace) a GGUF metadata key-value pair in the output file.
    #[must_use]
    pub fn with_kv_override(mut self, kv: KvOverride) -> Self {
        self.kv_overrides.push(kv);
        self
    }

    /// Override the quantization type for tensors whose name matches `pattern`.
    ///
    /// Can be called multiple times; overrides are applied in order.
    #[must_use]
    pub fn with_tensor_type_override(mut self, ov: TensorTypeOverride) -> Self {
        self.tt_overrides.push(ov);
        self
    }

    /// Mark a layer index for pruning (removal) from the output model.
    #[must_use]
    pub fn with_pruned_layer(mut self, layer: i32) -> Self {
        self.prune_layers.push(layer);
        self
    }

    /// Mark multiple layer indices for pruning.
    #[must_use]
    pub fn with_pruned_layers(mut self, layers: impl IntoIterator<Item = i32>) -> Self {
        self.prune_layers.extend(layers);
        self
    }

    /// Pick each tensor's type automatically to meet a size budget, instead of
    /// applying the `ftype` mix.
    ///
    /// Requires an imatrix ([`Self::with_imatrix`]) — llama.cpp fails the
    /// quantization without one — and overrides [`Self::with_pure`]. Tensor
    /// type overrides and the output / token-embedding types stay pinned.
    /// Scoring is estimated from the weights and the imatrix.
    #[must_use]
    pub fn with_target(mut self, target: QuantTarget) -> Self {
        self.target = Some(target);
        self
    }

    /// Never pick `ty` during [`Self::with_target`] selection. May be called
    /// repeatedly. A type pinned by an override is kept regardless.
    #[must_use]
    pub fn with_target_exclude(mut self, ty: GgmlType) -> Self {
        if !self.target_exclude.contains(&ty) {
            self.target_exclude.push(ty);
        }
        self
    }

    /// File where [`Self::with_target`] selection saves its per-tensor
    /// measurements, and reuses them on a later run with the same model.
    ///
    /// # Errors
    ///
    /// Returns [`NulError`] if `path` contains an interior null byte.
    pub fn with_state_file(mut self, path: impl Into<Vec<u8>>) -> Result<Self, NulError> {
        self.state_file = Some(CString::new(path)?);
        Ok(self)
    }

    /// Build the raw C struct, together with the temporary backing storage
    /// that must outlive the struct.  Returns `(raw_params, _guards)`.
    ///
    /// This is `pub(crate)` so that `model_quantize` can call it safely while
    /// holding all the guards alive.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn to_raw(&self) -> RawQuantizeParamsGuard<'_> {
        // ── imatrix ─────────────────────────────────────────────────────────
        // Build a null-terminated array of llama_model_imatrix_data.
        // The `name` and `data` pointers point directly into our owned Vecs.
        let imatrix_c: Vec<llama_cpp_sys_4::llama_model_imatrix_data> = self
            .imatrix
            .iter()
            .map(|e| llama_cpp_sys_4::llama_model_imatrix_data {
                name: e.name.as_ptr(),
                data: e.data.as_ptr(),
                size: e.data.len(),
            })
            .chain(std::iter::once(llama_cpp_sys_4::llama_model_imatrix_data {
                name: null(),
                data: null(),
                size: 0,
            }))
            .collect();

        // ── kv_overrides ────────────────────────────────────────────────────
        // null-terminated by a sentinel with key[0] == 0
        let kv_c: Vec<llama_cpp_sys_4::llama_model_kv_override> = self
            .kv_overrides
            .iter()
            .map(|kv| {
                let mut raw = llama_cpp_sys_4::llama_model_kv_override {
                    key: [0; 128],
                    tag: 0,
                    __bindgen_anon_1: llama_cpp_sys_4::llama_model_kv_override__bindgen_ty_1 {
                        val_i64: 0,
                    },
                };
                // Copy key bytes (up to 127 chars + NUL).
                let bytes = kv.key.to_bytes_with_nul();
                let copy_len = bytes.len().min(128);
                for (dst, &src) in raw.key.iter_mut().zip(bytes[..copy_len].iter()) {
                    // `c_char` is `i8` on x86_64 but `u8` on ARM64/Android; `as _`
                    // infers the target signedness on every platform (issue #306).
                    // The wrap on `i8` targets is intentional: llama.cpp reads the
                    // key back as bytes, so the bit pattern is what matters.
                    #[allow(clippy::cast_possible_wrap)]
                    {
                        *dst = src as _;
                    }
                }
                match &kv.value {
                    KvOverrideValue::Int(v) => {
                        raw.tag = llama_cpp_sys_4::LLAMA_KV_OVERRIDE_TYPE_INT;
                        raw.__bindgen_anon_1 =
                            llama_cpp_sys_4::llama_model_kv_override__bindgen_ty_1 { val_i64: *v };
                    }
                    KvOverrideValue::Float(v) => {
                        raw.tag = llama_cpp_sys_4::LLAMA_KV_OVERRIDE_TYPE_FLOAT;
                        raw.__bindgen_anon_1 =
                            llama_cpp_sys_4::llama_model_kv_override__bindgen_ty_1 { val_f64: *v };
                    }
                    KvOverrideValue::Bool(v) => {
                        raw.tag = llama_cpp_sys_4::LLAMA_KV_OVERRIDE_TYPE_BOOL;
                        raw.__bindgen_anon_1 =
                            llama_cpp_sys_4::llama_model_kv_override__bindgen_ty_1 { val_bool: *v };
                    }
                    KvOverrideValue::Str(s) => {
                        raw.tag = llama_cpp_sys_4::LLAMA_KV_OVERRIDE_TYPE_STR;
                        raw.__bindgen_anon_1 =
                            llama_cpp_sys_4::llama_model_kv_override__bindgen_ty_1 { val_str: *s };
                    }
                }
                raw
            })
            .chain(std::iter::once(llama_cpp_sys_4::llama_model_kv_override {
                key: [0; 128],
                tag: 0,
                __bindgen_anon_1: llama_cpp_sys_4::llama_model_kv_override__bindgen_ty_1 {
                    val_i64: 0,
                },
            }))
            .collect();

        // ── tt_overrides ────────────────────────────────────────────────────
        // null-terminated by { null, GGML_TYPE_COUNT }
        let tt_c: Vec<llama_cpp_sys_4::llama_model_tensor_override> = self
            .tt_overrides
            .iter()
            .map(|ov| llama_cpp_sys_4::llama_model_tensor_override {
                pattern: ov.pattern.as_ptr(),
                type_: ov.ty as llama_cpp_sys_4::ggml_type,
            })
            .chain(std::iter::once(
                llama_cpp_sys_4::llama_model_tensor_override {
                    pattern: null(),
                    type_: llama_cpp_sys_4::GGML_TYPE_COUNT,
                },
            ))
            .collect();

        // ── prune_layers ─────────────────────────────────────────────────────
        // -1-terminated
        let mut prune_c = self.prune_layers.clone();
        prune_c.push(-1);

        // ── target_exclude ──────────────────────────────────────────────────
        // GGML_TYPE_COUNT-terminated
        let exclude_c: Vec<llama_cpp_sys_4::ggml_type> = self
            .target_exclude
            .iter()
            .map(|&ty| ty as llama_cpp_sys_4::ggml_type)
            .chain(std::iter::once(llama_cpp_sys_4::GGML_TYPE_COUNT))
            .collect();
        let (target_bpw, target_size) = QuantTarget::as_raw(self.target);

        // ── assemble ────────────────────────────────────────────────────────
        let raw = llama_cpp_sys_4::llama_model_quantize_params {
            nthread: self.nthread,
            ftype: self.ftype as llama_cpp_sys_4::llama_ftype,
            output_tensor_type: self
                .output_tensor_type
                .map_or(llama_cpp_sys_4::GGML_TYPE_COUNT, |t| {
                    t as llama_cpp_sys_4::ggml_type
                }),
            token_embedding_type: self
                .token_embedding_type
                .map_or(llama_cpp_sys_4::GGML_TYPE_COUNT, |t| {
                    t as llama_cpp_sys_4::ggml_type
                }),
            allow_requantize: self.allow_requantize,
            quantize_output_tensor: self.quantize_output_tensor,
            only_copy: self.only_copy,
            pure_: self.pure,
            keep_split: self.keep_split,
            dry_run: self.dry_run,
            max_buf_size: self.max_buf_size,
            imatrix: if self.imatrix.is_empty() {
                null()
            } else {
                imatrix_c.as_ptr()
            },
            kv_overrides: if self.kv_overrides.is_empty() {
                null()
            } else {
                kv_c.as_ptr()
            },
            tt_overrides: if self.tt_overrides.is_empty() {
                null()
            } else {
                tt_c.as_ptr()
            },
            prune_layers: if self.prune_layers.is_empty() {
                null()
            } else {
                prune_c.as_ptr()
            },
            // Activations, statistics and delta-KL probes come from the newer
            // imatrix format, which this crate does not load; without them
            // llama.cpp scores candidate types from the weights and imatrix.
            activations: null(),
            statistics: null(),
            stats_schema: null(),
            target_bpw,
            target_size,
            state_file: self.state_file.as_ref().map_or(null(), |p| p.as_ptr()),
            target_exclude: if self.target_exclude.is_empty() {
                null()
            } else {
                exclude_c.as_ptr()
            },
            abort_callback: None,
            abort_callback_data: null_mut(),
            dkl_probes: null(),
        };

        RawQuantizeParamsGuard {
            raw,
            _imatrix_c: imatrix_c,
            _kv_c: kv_c,
            _tt_c: tt_c,
            _prune_c: prune_c,
            _exclude_c: exclude_c,
            _marker: std::marker::PhantomData,
        }
    }
}

/// Temporary storage that keeps the C pointers inside a raw
/// `llama_model_quantize_params` valid.  Dropped after the quantize call, or
/// with the [`QuantPreview`] that holds it.
pub(crate) struct RawQuantizeParamsGuard<'a> {
    pub(crate) raw: llama_cpp_sys_4::llama_model_quantize_params,
    _imatrix_c: Vec<llama_cpp_sys_4::llama_model_imatrix_data>,
    _kv_c: Vec<llama_cpp_sys_4::llama_model_kv_override>,
    _tt_c: Vec<llama_cpp_sys_4::llama_model_tensor_override>,
    _prune_c: Vec<i32>,
    _exclude_c: Vec<llama_cpp_sys_4::ggml_type>,
    // tie lifetime to the source QuantizeParams so the string/data
    // pointers inside imatrix_c and tt_c stay valid
    _marker: std::marker::PhantomData<&'a QuantizeParams>,
}

// ─────────────────────────────────────────────────────────────────────────────
// TurboQuant – attention rotation
// ─────────────────────────────────────────────────────────────────────────────

/// Control the `TurboQuant` attention-rotation feature globally.
///
/// When enabled (the default), llama.cpp applies a Hadamard rotation to Q/K/V
/// tensors before storing them in the KV cache.  This significantly improves
/// quantization quality of the KV cache with near-zero overhead, as described
/// in llama.cpp PR #21038.
///
/// This function sets or clears the `LLAMA_ATTN_ROT_DISABLE` environment
/// variable, which llama.cpp reads once when a context (and its KV cache) is
/// first created.  Call it **before** creating any [`LlamaContext`] on the
/// current process.
///
/// # Thread safety
///
/// Mutating environment variables while other threads may be reading them is
/// undefined behaviour.  Call this function before spawning any threads that
/// use llama contexts, or ensure no contexts are being created concurrently.
///
/// # Example
///
/// ```no_run
/// // Disable the rotation for benchmarking purposes:
/// llama_cpp_4::quantize::set_attn_rot_disabled(true);
///
/// // Re-enable (default behaviour):
/// llama_cpp_4::quantize::set_attn_rot_disabled(false);
/// ```
///
/// [`LlamaContext`]: crate::context::LlamaContext
pub fn set_attn_rot_disabled(disabled: bool) {
    if disabled {
        // SAFETY: single-threaded context required by the caller.
        #[allow(unused_unsafe)]
        // SAFETY: setting an environment variable races with any concurrent
        // `getenv` elsewhere in the process. This is a deliberate opt-in
        // toggle meant to be set during setup, before threads that read it
        // exist; the function's docs say so.
        unsafe {
            std::env::set_var("LLAMA_ATTN_ROT_DISABLE", "1");
        }
    } else {
        #[allow(unused_unsafe)]
        // SAFETY: setting an environment variable races with any concurrent
        // `getenv` elsewhere in the process. This is a deliberate opt-in
        // toggle meant to be set during setup, before threads that read it
        // exist; the function's docs say so.
        unsafe {
            std::env::remove_var("LLAMA_ATTN_ROT_DISABLE");
        }
    }
}

/// Returns `true` if `TurboQuant` attention rotation is currently disabled.
#[must_use]
pub fn attn_rot_disabled() -> bool {
    std::env::var("LLAMA_ATTN_ROT_DISABLE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .is_some_and(|v| v != 0)
}

// ─────────────────────────────────────────────────────────────────────────────
// Quantization preview
// ─────────────────────────────────────────────────────────────────────────────

/// Ask llama.cpp what it *would* do, without writing a file.
///
/// [`crate::model_quantize`] is all-or-nothing: it reads a model, quantizes
/// every tensor, and writes the result. This exposes the decision layer
/// underneath — which tensors get quantized at all, and to which `ggml` type —
/// so a tool can show the plan, or estimate output size, before committing to
/// a run that may take minutes and tens of gigabytes.
///
/// The k-quant mixes are why this is not simply [`LlamaFtype::default_ggml_type`]:
/// they deliberately keep attention and output tensors at higher precision, so
/// the per-tensor answer differs from the ftype's nominal type.
///
/// Wraps `llama_quant_init` / `llama_quant_free`.
pub struct QuantPreview<'model> {
    qs: std::ptr::NonNull<llama_cpp_sys_4::quantize_state_impl>,
    // `llama_quant_init` keeps the params *pointer* and reads through it on
    // every later call, so the raw params — and the buffers they point into —
    // must outlive `qs`. `Drop` frees `qs` first; the fields then drop in
    // declaration order, the guard before the params it borrows. Both are
    // boxed so moving `Self` does not move what llama.cpp points at.
    _raw: Box<RawQuantizeParamsGuard<'static>>,
    params: Box<QuantizeParams>,
    // The state borrows the model it was built from.
    _model: std::marker::PhantomData<&'model crate::model::LlamaModel>,
}

impl std::fmt::Debug for QuantPreview<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantPreview")
            .field("qs", &self.qs)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl Drop for QuantPreview<'_> {
    fn drop(&mut self) {
        // SAFETY: this runs once from `Drop` on a non-null handle, and nothing reads it
        // afterwards.
        unsafe { llama_cpp_sys_4::llama_quant_free(self.qs.as_ptr()) }
    }
}

impl<'model> QuantPreview<'model> {
    /// Build a preview for `model` under `params`.
    ///
    /// # Errors
    ///
    /// Returns [`QuantPreviewError::Init`] if llama.cpp could not build the
    /// quantization state, which happens for a model it cannot quantize.
    pub fn new(
        model: &'model crate::model::LlamaModel,
        params: &QuantizeParams,
    ) -> Result<Self, QuantPreviewError> {
        let params = Box::new(params.clone());
        // SAFETY: only the lifetime changes. The guard borrows `*params`, a
        // heap allocation that does not move when the box does, and `Self`
        // drops the guard before the params (see the field order).
        let guard = Box::new(unsafe {
            std::mem::transmute::<RawQuantizeParamsGuard<'_>, RawQuantizeParamsGuard<'static>>(
                params.to_raw(),
            )
        });
        // The guarded wrapper: `llama_quant_init` throws for a model it cannot
        // quantize, and that unwinding into Rust aborts the process.
        // SAFETY: `guard.raw` and everything it points into live as long as
        // the returned state, which `Self` keeps alongside them; the library
        // owns whatever it returns.
        let qs = unsafe {
            llama_cpp_sys_4::llama_quant_init_guarded(model.model.as_ptr(), &raw const guard.raw)
        };
        std::ptr::NonNull::new(qs)
            .map(|qs| Self {
                qs,
                _raw: guard,
                params,
                _model: std::marker::PhantomData,
            })
            .ok_or(QuantPreviewError::Init)
    }

    /// Whether this tensor would be quantized at all.
    ///
    /// llama.cpp skips 1-D tensors, tensors below a size threshold, and ones
    /// whose name marks them as needing full precision — so a `false` here is
    /// the usual reason a tensor keeps its original type.
    ///
    /// Requires the `ggml` feature, which is what exposes [`crate::ggml::GgmlTensor`].
    #[cfg(feature = "ggml")]
    #[must_use]
    pub fn allows_quantization(&self, tensor: &crate::ggml::GgmlTensor) -> bool {
        // 1 = yes, 0 = no, -1 = the underlying call threw and was caught.
        // SAFETY: the arguments are either scalars or pointers that outlive the call, and
        // the library owns whatever it returns.
        let rc = unsafe {
            llama_cpp_sys_4::llama_quant_tensor_allows_quantization_guarded(
                self.qs.as_ptr(),
                tensor.as_ptr(),
            )
        };
        rc == 1
    }

    /// Compute the storage type each tensor would be assigned under `ftype`.
    ///
    /// Every tensor passed must already satisfy [`Self::allows_quantization`] —
    /// upstream states the caller filters first, and does not re-check.
    ///
    /// An entry is `None` when llama.cpp picks a `ggml` type this crate's
    /// [`GgmlType`] does not know.
    ///
    /// # Errors
    ///
    /// Returns [`QuantPreviewError::NotQuantizable`] naming the first tensor
    /// that fails the filter, rather than letting llama.cpp decide what to do
    /// with it.
    ///
    /// Requires the `ggml` feature.
    #[cfg(feature = "ggml")]
    pub fn compute_types(
        &self,
        tensors: &[&crate::ggml::GgmlTensor],
        ftype: LlamaFtype,
    ) -> Result<Vec<Option<GgmlType>>, QuantPreviewError> {
        if tensors.is_empty() {
            return Ok(Vec::new());
        }
        for tensor in tensors {
            if !self.allows_quantization(tensor) {
                return Err(QuantPreviewError::NotQuantizable(tensor.name().to_owned()));
            }
        }

        let mut raw_tensors: Vec<*mut llama_cpp_sys_4::ggml_tensor> =
            tensors.iter().map(|t| t.as_ptr()).collect();
        let mut out = vec![0 as llama_cpp_sys_4::ggml_type; tensors.len()];
        // SAFETY: the arguments are either scalars or pointers that outlive the call, and
        // the library owns whatever it returns.
        let rc = unsafe {
            llama_cpp_sys_4::llama_quant_compute_types_guarded(
                self.qs.as_ptr(),
                ftype.into(),
                raw_tensors.as_mut_ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if rc != 0 {
            return Err(QuantPreviewError::Init);
        }
        Ok(out
            .into_iter()
            .map(|t| GgmlType::try_from(t).ok())
            .collect())
    }
}

/// Failure building or using a [`QuantPreview`].
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum QuantPreviewError {
    /// llama.cpp could not build a quantization state for this model.
    #[error("could not initialize quantization state")]
    Init,
    /// A tensor that would not be quantized was passed to
    /// `QuantPreview::compute_types` (which requires the `ggml` feature).
    #[error("tensor {0:?} is not quantizable; filter with allows_quantization first")]
    NotQuantizable(String),
    /// The mock-model descriptor contained an interior NUL byte.
    #[error("architecture name contained an interior NUL byte")]
    Nul(#[from] NulError),
    /// llama.cpp could not build a model from the descriptor.
    #[error("could not build a mock model from the descriptor")]
    MockModel,
}

/// Shape of a synthetic model, for previewing a quantization plan without a
/// real checkpoint on disk.
///
/// Upstream marks `llama_quant_model_from_metadata` as being for testing; it is
/// exposed here for the same reason — it lets you ask "what would a `Q4_K_M` of a
/// model this shape look like?" without downloading one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantModelDesc {
    /// Architecture name, e.g. `"llama"`.
    pub architecture: String,
    /// Embedding dimension.
    pub n_embd: u32,
    /// Feed-forward dimension.
    pub n_ff: u32,
    /// Number of layers.
    pub n_layer: u32,
    /// Number of attention heads.
    pub n_head: u32,
    /// Number of key/value heads.
    pub n_head_kv: u32,
    /// Number of experts (0 for a dense model).
    pub n_expert: u32,
    /// Per-head key dimension.
    pub n_embd_head_k: u32,
    /// Per-head value dimension.
    pub n_embd_head_v: u32,
}

impl QuantModelDesc {
    /// A dense llama-shaped descriptor with the given dimensions.
    #[must_use]
    pub fn llama(n_embd: u32, n_ff: u32, n_layer: u32, n_head: u32) -> Self {
        Self {
            architecture: "llama".to_owned(),
            n_embd,
            n_ff,
            n_layer,
            n_head,
            n_head_kv: n_head,
            n_expert: 0,
            n_embd_head_k: n_embd / n_head.max(1),
            n_embd_head_v: n_embd / n_head.max(1),
        }
    }

    /// Build a synthetic model from this descriptor.
    ///
    /// The returned model owns llama.cpp memory and frees it on drop, exactly
    /// like a loaded one — it simply has no weights.
    ///
    /// # Errors
    ///
    /// Returns [`QuantPreviewError::MockModel`] if llama.cpp rejects the
    /// descriptor, or [`QuantPreviewError::Nul`] for a bad architecture name.
    pub fn build(&self) -> Result<crate::model::LlamaModel, QuantPreviewError> {
        let arch = CString::new(self.architecture.as_str())?;
        let desc = llama_cpp_sys_4::llama_quant_model_desc {
            architecture: arch.as_ptr(),
            n_embd: self.n_embd,
            n_ff: self.n_ff,
            n_layer: self.n_layer,
            n_head: self.n_head,
            n_head_kv: self.n_head_kv,
            n_expert: self.n_expert,
            n_embd_head_k: self.n_embd_head_k,
            n_embd_head_v: self.n_embd_head_v,
        };
        // Guarded: an architecture llama.cpp does not know makes the raw entry
        // point throw, which aborts the process on the way back into Rust.
        let raw =
            // SAFETY: the arguments are either scalars or pointers that outlive the call, and
            // the library owns whatever it returns.
            unsafe { llama_cpp_sys_4::llama_quant_model_from_metadata_guarded(&raw const desc) };
        let ptr = std::ptr::NonNull::new(raw).ok_or(QuantPreviewError::MockModel)?;
        // SAFETY: upstream documents the result as owned by the caller and
        // freed with `llama_model_free`, which is what `LlamaModel` does.
        Ok(unsafe { crate::model::LlamaModel::from_raw(ptr) })
    }
}
