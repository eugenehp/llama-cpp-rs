//! Bindings to the llama.cpp library.
//!
//! As llama.cpp is a very fast moving target, this crate does not attempt to create a stable API
//! with all the rust idioms. Instead it provides safe wrappers around nearly direct bindings to
//! llama.cpp. This makes it easier to keep up with the changes in llama.cpp, but does mean that
//! the API is not as nice as it could be.
//!
//! # Quick start
//!
//! ```no_run
//! use llama_cpp_4::prelude::*;
//! use std::num::NonZeroU32;
//!
//! fn main() {
//!     let backend = LlamaBackend::init().unwrap();
//!     let model = LlamaModel::load_from_file(
//!         &backend,
//!         "model.gguf",
//!         &LlamaModelParams::default(),
//!     )
//!     .unwrap();
//!     let mut ctx = model
//!         .new_context(
//!             &backend,
//!             LlamaContextParams::default().with_n_ctx(NonZeroU32::new(2048)),
//!         )
//!         .unwrap();
//!
//!     let tokens = model.str_to_token("Hello, world!", AddBos::Always).unwrap();
//!     let mut batch = LlamaBatch::new(512, 1);
//!     for (i, &tok) in tokens.iter().enumerate() {
//!         batch
//!             .add(tok, i as i32, &[0], i == tokens.len() - 1)
//!             .unwrap();
//!     }
//!     ctx.decode(&mut batch).unwrap();
//!
//!     let token = LlamaSampler::greedy().sample(&ctx, 0);
//!     let _piece = model.token_to_bytes(token, Special::Plaintext).unwrap();
//! }
//! ```
//!
//! # Examples in this repository
//!
//! - [simple](https://github.com/eugenehp/llama-cpp-rs/tree/main/examples/simple)
//! - [chat](https://github.com/eugenehp/llama-cpp-rs/tree/main/examples/chat)
//! - [embeddings](https://github.com/eugenehp/llama-cpp-rs/tree/main/examples/embeddings)
//! - [server](https://github.com/eugenehp/llama-cpp-rs/tree/main/examples/server)
//! - [mtp](https://github.com/eugenehp/llama-cpp-rs/tree/main/examples/mtp) — MTP speculative decoding via [`crate::mtp::MtpSession`]
//! - [eagle](https://github.com/eugenehp/llama-cpp-rs/tree/main/examples/eagle) — EAGLE-3 speculative decoding via [`crate::eagle::Eagle3Session`]
//!
//! # Advanced: tensor capture
//!
//! Use [`TensorCapture`] with [`LlamaContextParams::with_tensor_capture`] to read
//! per-layer hidden states (or other named graph nodes) during
//! [`LlamaContext::decode`]. See [`context::tensor_capture`] for a full example.
//!
//! # Prelude
//!
//! For the types used in most inference programs, import [`prelude`]:
//!
//! ```
//! use llama_cpp_4::prelude::*;
//! ```
//!
//! The same core types are also re-exported at the crate root (e.g.
//! [`LlamaModel`], [`LlamaBackend`]) so you can pick whichever import style
//! you prefer. See [`prelude`] for a full list and additional examples (chat,
//! embeddings, memory estimation).
//!
//! # Feature Flags
//!
//! - `cuda` enables CUDA GPU support.
//! - `metal` enables Apple Metal GPU support.
//! - `vulkan` enables Vulkan GPU support (AMD / Intel / cross-platform).
//! - `native` enables host-CPU optimisations (`-march=native`).
//! - `openmp` enables OpenMP multi-core CPU parallelism (on by default).
//! - `rpc` enables RPC backend support for distributed inference across multiple machines.
//! - `mtmd` enables multimodal (image + audio) support via `libmtmd`.
#![deny(clippy::undocumented_unsafe_blocks)]

use std::ffi::NulError;
use std::fmt::Debug;
use std::num::NonZeroI32;

use crate::llama_batch::BatchAddError;
use std::os::raw::c_int;
use std::path::PathBuf;
use std::string::FromUtf8Error;

mod cfile;

pub mod chat;
pub mod common;
pub mod common_sampler;
pub mod context;
pub mod eagle;
pub mod fit;
#[cfg(feature = "ggml")]
pub mod ggml;
pub mod llama_backend;
pub mod llama_batch;
pub mod llama_batch_ext;

/// The C `FILE` type, re-exported so callers can name it without taking a
/// direct dependency on `llama-cpp-sys-4`.
///
/// Needed by the `*_from_file_ptr` constructors —
/// [`LlamaModel::load_from_file_ptr`](model::LlamaModel::load_from_file_ptr)
/// and
/// [`LlamaModel::lora_adapter_init_from_file_ptr`](model::LlamaModel::lora_adapter_init_from_file_ptr)
/// — which read a GGUF from an already-open handle at its current position.
/// For the common case of an adapter embedded at a byte offset, prefer the safe
/// [`LlamaModel::lora_adapter_init_at_offset`](model::LlamaModel::lora_adapter_init_at_offset),
/// which needs none of this.
pub use llama_cpp_sys_4::FILE;
pub mod model;
pub mod mtp;
pub mod ngram;
pub mod prelude;
pub mod quantize;
pub mod runtime;
pub mod sampling;
// Plumbing shared by the shim-backed modules; not part of the public surface.
mod shim;

/// The error type every shim-backed module shares.
///
/// [`chat::ChatError`], [`ngram::NgramError`], [`common_sampler::CommonSamplerError`]
/// and [`runtime::RuntimeError`] are all aliases of this one type: the C shims
/// share a status enum and a thread-local error buffer, so they share an error.
/// Re-exported here because those aliases are public API and their variants
/// should be documented somewhere reachable.
pub use crate::shim::ShimError;
pub mod speculative;
pub mod token;
pub mod token_type;

#[cfg(feature = "rpc")]
pub mod rpc;

#[cfg(feature = "mtmd")]
pub mod mtmd;

/// A failable result from a llama.cpp function.
pub type Result<T> = std::result::Result<T, LLamaCppError>;

/// All errors that can occur in the llama-cpp crate.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LLamaCppError {
    /// The backend was already initialized. This can generally be ignored as initializing the backend
    /// is idempotent.
    #[error("BackendAlreadyInitialized")]
    BackendAlreadyInitialized,
    /// There was an error while get the chat template from model.
    #[error("{0}")]
    ChatTemplateError(#[from] ChatTemplateError),
    /// There was an error while decoding a batch.
    #[error("{0}")]
    DecodeError(#[from] DecodeError),
    /// There was an error while encoding a batch.
    #[error("{0}")]
    EncodeError(#[from] EncodeError),
    /// There was an error loading a model.
    #[error("{0}")]
    LlamaModelLoadError(#[from] LlamaModelLoadError),
    /// There was an error creating a new model context.
    #[error("{0}")]
    LlamaContextLoadError(#[from] LlamaContextLoadError),
    /// There was an error adding a token to a batch.
    #[error["{0}"]]
    BatchAddError(#[from] BatchAddError),
    /// see [`EmbeddingsError`]
    #[error(transparent)]
    EmbeddingError(#[from] EmbeddingsError),
}

/// There was an error while getting the chat template from a model.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum ChatTemplateError {
    /// the buffer was too small.
    #[error("The buffer was too small. However, a buffer size of {0} would be just large enough.")]
    BuffSizeError(usize),
    /// gguf has no chat template
    #[error("the model has no meta val - returned code {0}")]
    MissingTemplate(i32),
    /// The chat template was not valid utf8.
    #[error(transparent)]
    Utf8Error(#[from] std::str::Utf8Error),
}

/// Error retrieving a string from the model (e.g. description, metadata key/value).
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum StringFromModelError {
    /// The C function returned a negative error code.
    #[error("llama.cpp returned error code {0}")]
    ReturnedError(i32),
    /// The returned bytes were not valid UTF-8.
    #[error(transparent)]
    Utf8Error(#[from] std::str::Utf8Error),
}

/// Failed to Load context
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LlamaContextLoadError {
    /// llama.cpp returned null
    #[error("null reference from llama.cpp")]
    NullReturn,
}

/// Failed to decode a batch.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum DecodeError {
    /// A Rust tensor callback failed or unwound after native execution began.
    #[error(transparent)]
    TensorCallback(#[from] context::TensorCallbackFailure),
    /// No kv cache slot was available.
    #[error("Decode Error 1: NoKvCacheSlot")]
    NoKvCacheSlot,
    /// The number of tokens in the batch was 0.
    #[error("Decode Error -1: n_tokens == 0")]
    NTokensZero,
    /// A decode lifecycle hook vetoed the decode (native returned `-4`). The
    /// specific cause is normally surfaced via [`DecodeError::TensorCallback`];
    /// this is the fallback when no Rust-side failure was recorded.
    #[error("Decode Error -4: vetoed by a decode lifecycle hook")]
    VetoedByDecodeHook,
    /// An unknown error occurred.
    #[error("Decode Error {0}: unknown")]
    Unknown(c_int),
}

/// Failed to decode a batch.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum EncodeError {
    /// No kv cache slot was available.
    #[error("Encode Error 1: NoKvCacheSlot")]
    NoKvCacheSlot,
    /// The number of tokens in the batch was 0.
    #[error("Encode Error -1: n_tokens == 0")]
    NTokensZero,
    /// An unknown error occurred.
    #[error("Encode Error {0}: unknown")]
    Unknown(c_int),
}

/// Failed to run a [`LlamaBatchExt`](llama_batch_ext::LlamaBatchExt) through a
/// context.
///
/// `llama_process` returns the same codes as `llama_decode`; the first two
/// variants are checks this crate makes before calling it.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum ProcessError {
    /// The batch was built for a different context. A
    /// [`LlamaBatchExt`](llama_batch_ext::LlamaBatchExt) captures its
    /// context's batch size, sequence count and memory module, so it cannot be
    /// handed to another one.
    #[error("this batch was built for a different llama context")]
    ContextMismatch,
    /// The context owns tensor transactions, which are driven by hooks patched
    /// into `llama_decode`. `llama_process` does not pass through them, so
    /// running the batch would leave the transactions silently inert — use
    /// [`LlamaContext::decode`](context::LlamaContext::decode) with a
    /// [`llama_batch::LlamaBatch`] instead.
    #[error("llama_process() does not run the decode lifecycle hooks that this context's tensor transactions need; use decode() with a LlamaBatch")]
    TensorTransactionsUnsupported,
    /// An entry in the batch carries no input — neither a token id nor an
    /// input embedding. See
    /// [`LlamaBatchExt::has_incomplete_entry`](llama_batch_ext::LlamaBatchExt::has_incomplete_entry).
    #[error("batch entry {0} carries no input; clear the batch and rebuild it")]
    IncompleteEntry(i32),
    /// No kv cache slot was available.
    #[error("Process Error 1: NoKvCacheSlot")]
    NoKvCacheSlot,
    /// The batch held no entries.
    #[error("Process Error -1: n_tokens == 0")]
    NTokensZero,
    /// An unknown error occurred.
    #[error("Process Error {0}: unknown")]
    Unknown(c_int),
}

/// Failure reading or writing the pre-norm (`NextN`) device buffer.
#[derive(Debug, Clone, Copy, Eq, PartialEq, thiserror::Error)]
pub enum NextnRowsError {
    /// The caller's buffer is not a whole number of `n_embd_out`-wide rows.
    #[error("buffer of {len} floats is not a whole number of {width}-wide rows")]
    Shape {
        /// Length of the caller's buffer, in floats.
        len: usize,
        /// Row width llama.cpp uses, i.e. `n_embd_out`.
        width: usize,
    },
    /// llama.cpp declined the transfer — because the device buffer was never
    /// enabled with `set_embeddings_pre_norm_device`, because this context
    /// produces no pre-norm output, or because the requested rows run past the
    /// end of the buffer, which holds `n_batch + n_seq_max` of them.
    #[error("the pre-norm device buffer is not available on this context")]
    Unavailable,
}

/// When embedding related functions fail
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum EmbeddingsError {
    /// Embeddings weren't enabled in the context options
    #[error("Embeddings weren't enabled in the context options")]
    NotEnabled,
    /// Logits weren't enabled for the given token
    #[error("Logits were not enabled for the given token")]
    LogitsNotEnabled,
    /// The given sequence index exceeds the max sequence id
    #[error("Can't use sequence embeddings with a model supporting only LLAMA_POOLING_TYPE_NONE")]
    NonePoolType,
    /// The model's decision head writes one score per span, not a pooled
    /// embedding; read it with [`LlamaContext::pool_span_score`](context::LlamaContext::pool_span_score)
    #[error("a decision head writes one score per span, not a pooled embedding")]
    DecisionHead,
}

/// Decode a error from llama.cpp into a [`DecodeError`].
impl From<NonZeroI32> for DecodeError {
    fn from(value: NonZeroI32) -> Self {
        match value.get() {
            1 => DecodeError::NoKvCacheSlot,
            -1 => DecodeError::NTokensZero,
            -4 => DecodeError::VetoedByDecodeHook,
            i => DecodeError::Unknown(i),
        }
    }
}

/// Encode a error from llama.cpp into a [`EncodeError`].
impl From<NonZeroI32> for EncodeError {
    fn from(value: NonZeroI32) -> Self {
        match value.get() {
            1 => EncodeError::NoKvCacheSlot,
            -1 => EncodeError::NTokensZero,
            i => EncodeError::Unknown(i),
        }
    }
}

/// Decode an error from `llama_process` into a [`ProcessError`].
impl From<NonZeroI32> for ProcessError {
    fn from(value: NonZeroI32) -> Self {
        match value.get() {
            1 => ProcessError::NoKvCacheSlot,
            -1 => ProcessError::NTokensZero,
            i => ProcessError::Unknown(i),
        }
    }
}

/// An error that can occur when loading a model.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LlamaModelLoadError {
    /// There was a null byte in a provided string and thus it could not be converted to a C string.
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),
    /// llama.cpp returned a nullptr - this could be many different causes.
    #[error("null result from llama cpp")]
    NullResult,
    /// Failed to convert the path to a rust str. This means the path was not valid unicode
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),
}

/// An error that can occur when loading a model.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LlamaLoraAdapterInitError {
    /// There was a null byte in a provided string and thus it could not be converted to a C string.
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),
    /// llama.cpp returned a nullptr - this could be many different causes.
    #[error("null result from llama cpp")]
    NullResult,
    /// Failed to convert the path to a rust str. This means the path was not valid unicode
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),
    /// The adapter file could not be opened.
    #[error("failed to open {path}: {reason}")]
    FileOpen {
        /// Path that could not be opened.
        path: PathBuf,
        /// What the OS reported.
        reason: String,
    },
    /// The adapter file could not be positioned at the requested offset.
    #[error("failed to seek {path} to offset {offset}: {reason}")]
    FileSeek {
        /// Path being read.
        path: PathBuf,
        /// Offset that was requested.
        offset: u64,
        /// What the OS reported.
        reason: String,
    },
}

/// An error that can occur when loading a model.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LlamaLoraAdapterSetError {
    /// llama.cpp returned a non-zero error code.
    #[error("error code from llama cpp")]
    ErrorResult(i32),
}

/// An error that can occur when loading a model.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LlamaLoraAdapterRemoveError {
    /// llama.cpp returned a non-zero error code.
    #[error("error code from llama cpp")]
    ErrorResult(i32),
}

/// get the time (in microseconds) according to llama.cpp
/// ```
/// # use llama_cpp_4::llama_time_us;
/// let time = llama_time_us();
/// assert!(time > 0);
/// ```
#[must_use]
pub fn llama_time_us() -> i64 {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_time_us() }
}

/// get the max number of devices according to llama.cpp (this is generally cuda devices)
/// ```
/// # use llama_cpp_4::max_devices;
/// let max_devices = max_devices();
/// assert!(max_devices >= 0);
/// ```
#[must_use]
pub fn max_devices() -> usize {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_max_devices() }
}

/// is memory mapping supported according to llama.cpp
/// ```
/// # use llama_cpp_4::mmap_supported;
/// let mmap_supported = mmap_supported();
/// if mmap_supported {
///   println!("mmap_supported!");
/// }
/// ```
#[must_use]
pub fn mmap_supported() -> bool {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_supports_mmap() }
}

/// is memory locking supported according to llama.cpp
/// ```
/// # use llama_cpp_4::mlock_supported;
/// let mlock_supported = mlock_supported();
/// if mlock_supported {
///    println!("mlock_supported!");
/// }
/// ```
#[must_use]
pub fn mlock_supported() -> bool {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_supports_mlock() }
}

/// An error that can occur when converting a token to a string.
#[derive(Debug, thiserror::Error, Clone)]
#[non_exhaustive]
pub enum TokenToStringError {
    /// the token type was unknown
    #[error("Unknown Token Type")]
    UnknownTokenType,
    /// There was insufficient buffer space to convert the token to a string.
    #[error("Insufficient Buffer Space {0}")]
    InsufficientBufferSpace(c_int),
    /// Caller-owned storage exceeds llama.cpp's signed buffer-length type.
    #[error("piece buffer capacity {0} exceeds the native c_int bound")]
    BufferCapacityExceeded(usize),
    /// llama.cpp reported a positive piece length outside the supplied buffer.
    #[error("native piece length {returned} exceeds buffer capacity {capacity}")]
    NativePieceLength {
        /// Positive length returned by llama.cpp.
        returned: c_int,
        /// Supplied caller-owned capacity.
        capacity: usize,
    },
    /// The token was not valid utf8.
    #[error("FromUtf8Error {0}")]
    FromUtf8Error(#[from] FromUtf8Error),
}

/// Failed to convert a string to a token sequence.
#[derive(Debug, thiserror::Error)]
pub enum StringToTokenError {
    /// the string contained a null byte and thus could not be converted to a c string.
    #[error("{0}")]
    NulError(#[from] NulError),
    /// The string contained an interior NUL at the reported byte.
    #[error("input contains an interior NUL at byte {0}")]
    InteriorNul(usize),
    #[error("{0}")]
    /// Failed to convert a provided integer to a [`c_int`].
    CIntConversionError(#[from] std::num::TryFromIntError),
    /// llama.cpp reported a positive token count outside the supplied buffer.
    #[error("native token count {returned} exceeds buffer capacity {capacity}")]
    NativeTokenCount {
        /// Positive count returned by llama.cpp.
        returned: c_int,
        /// Supplied caller-owned capacity.
        capacity: usize,
    },
}

/// Failed to apply model chat template.
#[derive(Debug, thiserror::Error)]
pub enum NewLlamaChatMessageError {
    /// the string contained a null byte and thus could not be converted to a c string.
    #[error("{0}")]
    NulError(#[from] NulError),
}

/// Failed to apply model chat template.
#[derive(Debug, thiserror::Error)]
pub enum ApplyChatTemplateError {
    /// the buffer was too small.
    #[error("The buffer was too small. Please contact a maintainer and we will update it.")]
    BuffSizeError,
    /// the string contained a null byte and thus could not be converted to a c string.
    #[error("{0}")]
    NulError(#[from] NulError),
    /// the string could not be converted to utf8.
    #[error("{0}")]
    FromUtf8Error(#[from] FromUtf8Error),
}

/// Get the time in microseconds according to ggml
///
/// ```
/// # use std::time::Duration;
/// use llama_cpp_4::ggml_time_us;
///
/// let start = ggml_time_us();
///
/// std::thread::sleep(Duration::from_micros(10));
///
/// let end = ggml_time_us();
///
/// let elapsed = end - start;
///
/// assert!(elapsed >= 10)
#[must_use]
pub fn ggml_time_us() -> i64 {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::ggml_time_us() }
}

/// Checks if mlock is supported.
///
/// ```
/// # use llama_cpp_4::llama_supports_mlock;
///
/// if llama_supports_mlock() {
///   println!("mlock is supported!");
/// } else {
///   println!("mlock is not supported!");
/// }
/// ```
#[must_use]
pub fn llama_supports_mlock() -> bool {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_supports_mlock() }
}

/// Checks if GPU offload is supported.
///
/// Returns `true` if the library was compiled with GPU support (CUDA, Metal, Vulkan, etc.).
#[must_use]
pub fn supports_gpu_offload() -> bool {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_supports_gpu_offload() }
}

/// Checks if RPC backend is supported.
///
/// Returns `true` if the library was compiled with RPC support.
#[must_use]
pub fn supports_rpc() -> bool {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_supports_rpc() }
}

/// Version of the vendored llama.cpp this crate is linked against.
///
/// llama.cpp adopted semantic versioning in `b10470` / `v0.1.1`, so this is a
/// `MAJOR.MINOR.PATCH` string (with a `-dev` suffix for builds off a
/// non-release commit) rather than a `bNNNNN` build number. Useful for
/// reporting the exact upstream a binary carries, since the crate version and
/// the llama.cpp version move independently.
///
/// ```
/// # use llama_cpp_4::llama_version;
/// let version = llama_version();
/// assert!(!version.is_empty());
/// // e.g. "0.1.1"
/// assert!(version.starts_with(char::is_numeric));
/// ```
///
/// # Panics
///
/// Panics if the returned string is not valid UTF-8.
#[must_use]
pub fn llama_version() -> &'static str {
    // SAFETY: llama.cpp returns a pointer to a string literal baked in at
    // compile time, so it is non-null and lives for the life of the process.
    let c_str = unsafe { std::ffi::CStr::from_ptr(llama_cpp_sys_4::llama_version()) };
    c_str.to_str().expect("llama version is not valid UTF-8")
}

/// Get system information string.
///
/// Returns a string containing CPU features, build info, and other system details.
///
/// # Panics
///
/// Panics if the returned string is not valid UTF-8.
#[must_use]
pub fn print_system_info() -> String {
    // SAFETY: the pointer is non-null and points at a NUL-terminated string the
    // library owns, which outlives the borrow taken here.
    let c_str = unsafe { llama_cpp_sys_4::llama_print_system_info() };
    // SAFETY: the pointer is non-null and points at a NUL-terminated string the
    // library owns, which outlives the borrow taken here.
    let c_str = unsafe { std::ffi::CStr::from_ptr(c_str) };
    c_str
        .to_str()
        .expect("system info is not valid UTF-8")
        .to_owned()
}

/// Get the maximum number of parallel sequences supported.
#[must_use]
pub fn max_parallel_sequences() -> usize {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_max_parallel_sequences() }
}

/// Get the maximum number of tensor buffer type overrides.
#[must_use]
pub fn max_tensor_buft_overrides() -> usize {
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    unsafe { llama_cpp_sys_4::llama_max_tensor_buft_overrides() }
}

/// Get the name of a flash attention type.
///
/// # Panics
///
/// Panics if the returned string is not valid UTF-8.
#[must_use]
pub fn flash_attn_type_name(flash_attn_type: i32) -> String {
    // SAFETY: the pointer is non-null and points at a NUL-terminated string the
    // library owns, which outlives the borrow taken here.
    let c_str = unsafe { llama_cpp_sys_4::llama_flash_attn_type_name(flash_attn_type) };
    // SAFETY: the pointer is non-null and points at a NUL-terminated string the
    // library owns, which outlives the borrow taken here.
    let c_str = unsafe { std::ffi::CStr::from_ptr(c_str) };
    c_str
        .to_str()
        .expect("flash_attn_type_name is not valid UTF-8")
        .to_owned()
}

/// Get the string representation of a model metadata key.
///
/// # Panics
///
/// Panics if the returned string is not valid UTF-8.
#[must_use]
pub fn model_meta_key_str(key: u32) -> String {
    // SAFETY: the pointer is non-null and points at a NUL-terminated string the
    // library owns, which outlives the borrow taken here.
    let c_str = unsafe { llama_cpp_sys_4::llama_model_meta_key_str(key as _) };
    // SAFETY: the pointer is non-null and points at a NUL-terminated string the
    // library owns, which outlives the borrow taken here.
    let c_str = unsafe { std::ffi::CStr::from_ptr(c_str) };
    c_str
        .to_str()
        .expect("meta_key_str is not valid UTF-8")
        .to_owned()
}

/// Quantize a model file using typed [`crate::quantize::QuantizeParams`].
///
/// Returns `Ok(())` on success, or `Err(code)` with the non-zero error code
/// returned by `llama_model_quantize`.
///
/// # Panics
///
/// Panics if either path contains an interior null byte.
///
/// # Errors
///
/// Returns `Err(code)` with the non-zero status code from `llama_model_quantize`
/// when quantization fails.
///
/// # Example
///
/// ```no_run
/// use llama_cpp_4::quantize::{LlamaFtype, QuantizeParams};
///
/// let params = QuantizeParams::new(LlamaFtype::MostlyQ4KM)
///     .with_nthread(8)
///     .with_quantize_output_tensor(true);
///
/// llama_cpp_4::model_quantize("model-f16.gguf", "model-q4km.gguf", &params).unwrap();
/// ```
pub fn model_quantize(
    fname_inp: &str,
    fname_out: &str,
    params: &quantize::QuantizeParams,
) -> std::result::Result<(), u32> {
    let c_inp = std::ffi::CString::new(fname_inp).expect("input path contains null bytes");
    let c_out = std::ffi::CString::new(fname_out).expect("output path contains null bytes");
    let guard = params.to_raw();
    // SAFETY: the arguments are either scalars or pointers that outlive the call, and
    // the library owns whatever it returns.
    let rc = unsafe {
        llama_cpp_sys_4::llama_model_quantize(c_inp.as_ptr(), c_out.as_ptr(), &raw const guard.raw)
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Set the log callback.
///
/// # Safety
///
/// The callback and user data must remain valid for the lifetime of the application
/// or until the callback is replaced.
pub unsafe fn log_set(
    callback: llama_cpp_sys_4::ggml_log_callback,
    user_data: *mut std::ffi::c_void,
) {
    llama_cpp_sys_4::llama_log_set(callback, user_data);
}

/// Get the current log callback and user data.
///
/// # Safety
///
/// The caller must ensure the pointers are valid.
pub unsafe fn log_get(
    log_callback: *mut llama_cpp_sys_4::ggml_log_callback,
    user_data: *mut *mut std::ffi::c_void,
) {
    llama_cpp_sys_4::llama_log_get(log_callback, user_data);
}

/// Initialize optimizer state for fine-tuning.
///
/// # Safety
///
/// The context and model must be valid and compatible.
pub unsafe fn opt_init(
    ctx: *mut llama_cpp_sys_4::llama_context,
    model: *mut llama_cpp_sys_4::llama_model,
    params: llama_cpp_sys_4::llama_opt_params,
) {
    llama_cpp_sys_4::llama_opt_init(ctx, model, params);
}

/// Run one training epoch.
///
/// # Safety
///
/// All pointers and handles must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn opt_epoch(
    ctx: *mut llama_cpp_sys_4::llama_context,
    dataset: llama_cpp_sys_4::ggml_opt_dataset_t,
    result_train: llama_cpp_sys_4::ggml_opt_result_t,
    result_eval: llama_cpp_sys_4::ggml_opt_result_t,
    idata_split: i64,
    callback_train: llama_cpp_sys_4::ggml_opt_epoch_callback,
    callback_eval: llama_cpp_sys_4::ggml_opt_epoch_callback,
) {
    llama_cpp_sys_4::llama_opt_epoch(
        ctx,
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval,
    );
}

/// Parameter filter that accepts all tensors (for use with [`opt_init`]).
///
/// # Safety
///
/// The tensor pointer must be valid.
pub unsafe fn opt_param_filter_all(
    tensor: *const llama_cpp_sys_4::ggml_tensor,
    userdata: *mut std::ffi::c_void,
) -> bool {
    llama_cpp_sys_4::llama_opt_param_filter_all(tensor, userdata)
}

// ── Crate-root re-exports (see also [`prelude`]) ────────────────────────────
//
// These mirror the most common [`prelude`] exports so callers can write
// `llama_cpp_4::LlamaModel` without a glob import.

/// Parameters used when creating a context.
pub use context::params::LlamaContextParams;
/// One captured intermediate tensor from [`TensorCapture`].
pub use context::CapturedTensor;
/// Typed retained storage from an owned tensor transaction.
pub use context::CapturedTensorData;
/// An inference context tied to a model.
pub use context::LlamaContext;
/// Per-buffer memory usage entry from [`LlamaContext::memory_breakdown`].
pub use context::MemoryBreakdownEntry;
/// Access granted to an exact tensor selector.
pub use context::TensorAccess;
/// Exact sequence and causal-position metadata for one tensor row.
pub use context::TensorBatchRow;
/// A contained tensor callback failure.
pub use context::TensorCallbackFailure;
/// Hook `cb_eval` during decode to copy named graph tensors (layer hidden states, …).
pub use context::TensorCapture;
/// Typed Rust-owned tensor storage supplied to a transaction handler.
pub use context::TensorDataMut;
/// Element representation required by an exact tensor selector.
pub use context::TensorElementType;
pub use context::TensorFiniteValidation;
/// Mapping between selected tensor rows and the decode batch.
pub use context::TensorRowMapping;
/// Exact bounded graph-node contract.
pub use context::TensorSelector;
/// Validated tensor dimensions.
pub use context::TensorShape;
/// One synchronous owned tensor transaction.
pub use context::TensorTransaction;
/// Error returned by a transaction handler or selector validator.
pub use context::TensorTransactionError;
/// Safe synchronous tensor transaction handler.
pub use context::TensorTransactionHandler;
/// Owned pinned tensor callback program.
pub use context::TensorTransactions;
/// Native write-back decision returned by a transaction handler.
pub use context::TensorWriteback;
/// Complete retained tensor from one transaction.
pub use context::TransactionalTensorCapture;
/// Initialise the llama.cpp backend and hardware drivers.
pub use llama_backend::LlamaBackend;
/// Micro-batch submitted to [`LlamaContext::decode`].
pub use llama_batch::LlamaBatch;
/// Parameters used when loading a model.
pub use model::params::LlamaModelParams;
/// Controls whether tokenisation prepends a BOS token.
pub use model::AddBos;
/// A loaded GGUF model.
pub use model::LlamaModel;
/// Controls how special tokens are rendered as text.
pub use model::Special;
/// Sampler chain for token selection.
pub use sampling::LlamaSampler;
/// Failure while capturing or restoring versioned speculative state.
pub use speculative::SpeculativeStateError;
/// A single vocabulary token id.
pub use token::LlamaToken;
