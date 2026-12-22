//! A safe wrapper around `llama_model`.
use std::ffi::CStr;
use std::ffi::CString;
use std::fmt;
use std::num::NonZeroU16;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::ptr::NonNull;
use std::slice;

use llama_cpp_sys_4::{
    llama_adapter_lora, llama_adapter_lora_init, llama_chat_apply_template,
    llama_chat_builtin_templates, llama_chat_message, llama_detokenize, llama_init_from_model,
    llama_model, llama_model_chat_template, llama_model_cls_label, llama_model_decoder_start_token,
    llama_model_desc, llama_model_free, llama_model_ftype, llama_model_get_device,
    llama_model_get_tok_embd, llama_model_get_vocab, llama_model_has_decoder,
    llama_model_has_encoder, llama_model_is_diffusion, llama_model_is_hybrid,
    llama_model_is_recurrent, llama_model_load_from_file, llama_model_load_from_splits,
    llama_model_meta_count, llama_model_meta_key_by_index, llama_model_meta_val_str,
    llama_model_meta_val_str_by_index, llama_model_n_cls_out, llama_model_n_ctx_train,
    llama_model_n_devices, llama_model_n_embd, llama_model_n_embd_inp, llama_model_n_embd_out,
    llama_model_n_expert, llama_model_n_head, llama_model_n_head_kv, llama_model_n_layer,
    llama_model_n_layer_nextn, llama_model_n_params, llama_model_n_swa,
    llama_model_rope_freq_scale_train, llama_model_rope_type, llama_model_save_to_file,
    llama_model_size, llama_model_target_layer_ids, llama_model_target_layer_ids_n,
    llama_split_path, llama_split_prefix, llama_token_to_piece, llama_tokenize, llama_vocab,
    llama_vocab_type, LLAMA_VOCAB_TYPE_BPE, LLAMA_VOCAB_TYPE_SPM,
};

use crate::context::params::LlamaContextParams;
use crate::context::LlamaContext;
use crate::llama_backend::LlamaBackend;
use crate::model::params::LlamaModelParams;
use crate::quantize::LlamaFtype;
use crate::token::LlamaToken;
use crate::token_type::{LlamaTokenAttr, LlamaTokenAttrs};
use crate::{
    ApplyChatTemplateError, ChatTemplateError, LlamaContextLoadError, LlamaLoraAdapterInitError,
    LlamaModelLoadError, NewLlamaChatMessageError, StringFromModelError, StringToTokenError,
    TokenToStringError,
};

pub mod params;

/// Opaque ggml backend device handle returned by [`LlamaModel::get_device`].
///
/// Use [`Self::name`], [`Self::description`], [`Self::device_type`], and
/// [`Self::memory`] to inspect the device. The handle is valid for the lifetime
/// of the parent [`LlamaModel`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct LlamaBackendDevice {
    pub(crate) dev: llama_cpp_sys_4::ggml_backend_dev_t,
}

/// Backend device class (CPU, discrete GPU, integrated GPU, …).
//
// `GGML_BACKEND_DEVICE_TYPE_*` are `c_uint` under clang/gcc and `c_int` under
// MSVC. `as i32` compiles on both; the `cast_possible_wrap` allow covers the
// clang/gcc case (the device-type values are small and never wrap).
#[allow(clippy::cast_possible_wrap)]
#[repr(i32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LlamaBackendDeviceType {
    /// Host CPU backend.
    Cpu = llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_CPU as i32,
    /// Discrete GPU.
    Gpu = llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_GPU as i32,
    /// Integrated GPU.
    IntegratedGpu = llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_IGPU as i32,
    /// Accelerator device (e.g. BLAS / Hexagon).
    Accel = llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_ACCEL as i32,
    /// Meta / placeholder device entry.
    Meta = llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_META as i32,
}

impl From<llama_cpp_sys_4::ggml_backend_dev_type> for LlamaBackendDeviceType {
    fn from(value: llama_cpp_sys_4::ggml_backend_dev_type) -> Self {
        match value {
            llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_CPU => Self::Cpu,
            llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_GPU => Self::Gpu,
            llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_IGPU => Self::IntegratedGpu,
            llama_cpp_sys_4::GGML_BACKEND_DEVICE_TYPE_ACCEL => Self::Accel,
            _ => Self::Meta,
        }
    }
}

impl LlamaBackendDevice {
    /// Human-readable device name (e.g. `CUDA0`, `Metal`).
    ///
    /// # Errors
    ///
    /// Returns an error when the name pointer is null or not valid UTF-8.
    pub fn name(&self) -> Result<&str, StringFromModelError> {
        // SAFETY: a read through a live handle — the device, vocab or model
        // this borrows from — returning a pointer llama.cpp owns and keeps
        // valid; it is only checked and converted below, never freed here.
        let ptr = unsafe { llama_cpp_sys_4::ggml_backend_dev_name(self.dev) };
        if ptr.is_null() {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
        // it owns, which outlives the borrow taken here.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        cstr.to_str().map_err(StringFromModelError::Utf8Error)
    }

    /// Longer device description (often includes hardware name).
    ///
    /// # Errors
    ///
    /// Returns an error when the description pointer is null or not valid UTF-8.
    pub fn description(&self) -> Result<&str, StringFromModelError> {
        // SAFETY: a read through a live handle — the device, vocab or model
        // this borrows from — returning a pointer llama.cpp owns and keeps
        // valid; it is only checked and converted below, never freed here.
        let ptr = unsafe { llama_cpp_sys_4::ggml_backend_dev_description(self.dev) };
        if ptr.is_null() {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
        // it owns, which outlives the borrow taken here.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        cstr.to_str().map_err(StringFromModelError::Utf8Error)
    }

    /// Device class (CPU, GPU, integrated GPU, …).
    #[must_use]
    pub fn device_type(&self) -> LlamaBackendDeviceType {
        // SAFETY: `self.dev` is a device handle owned by ggml's static registry, which
        // outlives this borrow; the call only reads its class.
        unsafe { llama_cpp_sys_4::ggml_backend_dev_type(self.dev).into() }
    }

    /// Device memory `(free_bytes, total_bytes)`.
    #[must_use]
    pub fn memory(&self) -> (usize, usize) {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: `self.dev` is a device handle owned by ggml's static
        // registry, and `free`/`total` are stack locals ggml writes through.
        unsafe {
            llama_cpp_sys_4::ggml_backend_dev_memory(self.dev, &raw mut free, &raw mut total);
        }
        (free, total)
    }
}

/// Iterator over [`LlamaBackendDevice`] handles for a loaded model.
///
/// # Examples
///
/// ```no_run
/// use llama_cpp_4::prelude::*;
///
/// fn main() {
///     let backend = LlamaBackend::init().unwrap();
///     let model = LlamaModel::load_from_file(&backend, "model.gguf", &LlamaModelParams::default()).unwrap();
///     for dev in model.devices() {
///         let (free, total) = dev.memory();
///         println!("{}: {} / {} bytes free", dev.name().unwrap(), free, total);
///     }
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LlamaBackendDevices<'a> {
    model: &'a LlamaModel,
    next: i32,
}

#[allow(clippy::copy_iterator)]
impl Iterator for LlamaBackendDevices<'_> {
    type Item = LlamaBackendDevice;

    fn next(&mut self) -> Option<Self::Item> {
        let dev = self.model.get_device(self.next)?;
        self.next += 1;
        Some(dev)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = usize::try_from((self.model.n_devices() - self.next).max(0)).unwrap_or(0);
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for LlamaBackendDevices<'_> {}

/// A safe wrapper around `llama_model`.
#[derive(Debug)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LlamaModel {
    pub(crate) model: NonNull<llama_model>,
}

/// A safe wrapper around `llama_vocab`.
#[derive(Debug)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LlamaVocab {
    pub(crate) vocab: NonNull<llama_vocab>,
}

impl LlamaVocab {
    /// Get the number of tokens in the vocabulary.
    #[must_use]
    pub fn n_tokens(&self) -> i32 {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_n_tokens(self.vocab.as_ref()) }
    }

    /// Get the vocabulary type.
    ///
    /// # Panics
    ///
    /// Panics if the C API returns a vocabulary type that does not fit in `u32`.
    #[must_use]
    pub fn vocab_type(&self) -> u32 {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_type(self.vocab.as_ref()) as u32 }
    }

    /// Get the BOS token.
    #[must_use]
    pub fn bos(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_bos(self.vocab.as_ref()) })
    }

    /// Get the EOS token.
    #[must_use]
    pub fn eos(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_eos(self.vocab.as_ref()) })
    }

    /// Get the EOT (end of turn) token.
    #[must_use]
    pub fn eot(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_eot(self.vocab.as_ref()) })
    }

    /// Get the CLS (classification) token.
    ///
    /// Upstream removed `llama_vocab_cls` in `b12388` — its own deprecation
    /// note said "use `llama_vocab_bos` instead", because the two were the
    /// same token for every vocabulary that defined either. This resolves to
    /// [`bos`](Self::bos) accordingly.
    #[must_use]
    #[deprecated(
        since = "0.12.0",
        note = "upstream removed `llama_vocab_cls`; this is now an alias for `bos`"
    )]
    pub fn cls(&self) -> LlamaToken {
        self.bos()
    }

    /// Get the SEP (separator) token.
    #[must_use]
    pub fn sep(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_sep(self.vocab.as_ref()) })
    }

    /// Get the NL (newline) token.
    #[must_use]
    pub fn nl(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_nl(self.vocab.as_ref()) })
    }

    /// Get the PAD (padding) token.
    #[must_use]
    pub fn pad(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_pad(self.vocab.as_ref()) })
    }

    /// Get the FIM prefix token.
    #[must_use]
    pub fn fim_pre(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_fim_pre(self.vocab.as_ref()) })
    }

    /// Get the FIM suffix token.
    #[must_use]
    pub fn fim_suf(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_fim_suf(self.vocab.as_ref()) })
    }

    /// Get the FIM middle token.
    #[must_use]
    pub fn fim_mid(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_fim_mid(self.vocab.as_ref()) })
    }

    /// Get the FIM padding token.
    #[must_use]
    pub fn fim_pad(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_fim_pad(self.vocab.as_ref()) })
    }

    /// Get the FIM repository token.
    #[must_use]
    pub fn fim_rep(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_fim_rep(self.vocab.as_ref()) })
    }

    /// Get the FIM separator token.
    #[must_use]
    pub fn fim_sep(&self) -> LlamaToken {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_fim_sep(self.vocab.as_ref()) })
    }

    /// Check whether BOS should be added.
    #[must_use]
    pub fn get_add_bos(&self) -> bool {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_get_add_bos(self.vocab.as_ref()) }
    }

    /// Check whether EOS should be added.
    #[must_use]
    pub fn get_add_eos(&self) -> bool {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_get_add_eos(self.vocab.as_ref()) }
    }

    /// Check whether SEP should be added.
    #[must_use]
    pub fn get_add_sep(&self) -> bool {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_get_add_sep(self.vocab.as_ref()) }
    }

    /// Tokens the model itself declares should never be sampled.
    ///
    /// Read from the GGUF key `tokenizer.ggml.suppress_tokens`. Whisper-style
    /// models use this to bar non-speech tokens; most models declare none and
    /// this returns an empty slice. Feed the result to
    /// [`LlamaSampler::logit_bias`](crate::sampling::LlamaSampler::logit_bias)
    /// with `f32::NEG_INFINITY` to enforce it.
    ///
    /// The slice borrows the vocab's own array; it is valid for as long as the
    /// model is.
    #[must_use]
    pub fn suppress_tokens(&self) -> &[LlamaToken] {
        let mut n: i32 = 0;
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        let ptr = unsafe {
            llama_cpp_sys_4::llama_vocab_get_suppress_tokens(self.vocab.as_ref(), &raw mut n)
        };
        let Ok(n) = usize::try_from(n) else {
            return &[];
        };
        if ptr.is_null() || n == 0 {
            return &[];
        }
        // SAFETY: `LlamaToken` is `#[repr(transparent)]` over `llama_token`, so
        // the arrays have identical layout. The pointer is owned by the vocab
        // and outlives `&self`.
        unsafe { std::slice::from_raw_parts(ptr.cast::<LlamaToken>(), n) }
    }

    /// Get the text representation of a token.
    ///
    /// # Errors
    ///
    /// Returns an error if the text pointer is null or not valid UTF-8.
    pub fn get_text(&self, token: LlamaToken) -> Result<&str, StringFromModelError> {
        let bytes = self.get_text_bytes(token)?;
        std::str::from_utf8(bytes).map_err(StringFromModelError::Utf8Error)
    }

    /// Get the exact byte representation stored for a vocabulary token.
    ///
    /// Unlike [`Self::get_text`], this method does not require the token text
    /// to be valid UTF-8.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp reports a null text pointer.
    pub fn get_text_bytes(&self, token: LlamaToken) -> Result<&[u8], StringFromModelError> {
        // SAFETY: a read through a live handle — the device, vocab or model
        // this borrows from — returning a pointer llama.cpp owns and keeps
        // valid; it is only checked and converted below, never freed here.
        let ptr = unsafe { llama_cpp_sys_4::llama_vocab_get_text(self.vocab.as_ref(), token.0) };
        if ptr.is_null() {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
        // it owns, which outlives the borrow taken here.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        Ok(cstr.to_bytes())
    }

    /// Get the score of a token.
    #[must_use]
    pub fn get_score(&self, token: LlamaToken) -> f32 {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_get_score(self.vocab.as_ref(), token.0) }
    }

    /// Get the attributes of a token.
    ///
    /// # Panics
    ///
    /// Panics if the C API returns attributes that do not fit in `u32`.
    #[must_use]
    pub fn get_attr(&self, token: LlamaToken) -> u32 {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_get_attr(self.vocab.as_ref(), token.0) as u32 }
    }

    /// Check if a token is a control token.
    #[must_use]
    pub fn is_control(&self, token: LlamaToken) -> bool {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_is_control(self.vocab.as_ref(), token.0) }
    }

    /// Check if a token is an end-of-generation token.
    #[must_use]
    pub fn is_eog(&self, token: LlamaToken) -> bool {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        unsafe { llama_cpp_sys_4::llama_vocab_is_eog(self.vocab.as_ref(), token.0) }
    }

    /// Get the token mask value for the vocabulary.
    #[must_use]
    pub fn mask(&self) -> LlamaToken {
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        LlamaToken(unsafe { llama_cpp_sys_4::llama_vocab_mask(self.vocab.as_ref()) })
    }
}

/// A safe wrapper around `llama_adapter_lora`.
#[derive(Debug)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LlamaLoraAdapter {
    pub(crate) lora_adapter: NonNull<llama_adapter_lora>,
}

impl LlamaLoraAdapter {
    /// Get the number of metadata key-value pairs in the adapter.
    #[must_use]
    pub fn meta_count(&self) -> i32 {
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        unsafe { llama_cpp_sys_4::llama_adapter_meta_count(self.lora_adapter.as_ptr()) }
    }

    /// Get a metadata key by index.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is out of range or the key is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn meta_key_by_index(
        &self,
        index: i32,
        buf_size: usize,
    ) -> Result<String, StringFromModelError> {
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        let ret = unsafe {
            llama_cpp_sys_4::llama_adapter_meta_key_by_index(
                self.lora_adapter.as_ptr(),
                index,
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get a metadata value by key name.
    ///
    /// # Errors
    ///
    /// Returns an error if the key is not found or the value is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn meta_val_str(&self, key: &str, buf_size: usize) -> Result<String, StringFromModelError> {
        let c_key = CString::new(key).map_err(|_| StringFromModelError::ReturnedError(-1))?;
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        let ret = unsafe {
            llama_cpp_sys_4::llama_adapter_meta_val_str(
                self.lora_adapter.as_ptr(),
                c_key.as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get a metadata value by index.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is out of range or the value is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn meta_val_str_by_index(
        &self,
        index: i32,
        buf_size: usize,
    ) -> Result<String, StringFromModelError> {
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        let ret = unsafe {
            llama_cpp_sys_4::llama_adapter_meta_val_str_by_index(
                self.lora_adapter.as_ptr(),
                index,
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get all metadata as a list of `(key, value)` pairs.
    ///
    /// # Errors
    ///
    /// Returns an error if any key or value cannot be read or is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn metadata(&self) -> Result<Vec<(String, String)>, StringFromModelError> {
        let count = self.meta_count();
        let mut result = Vec::with_capacity(count as usize);
        for i in 0..count {
            let key = self.meta_key_by_index(i, 256)?;
            let val = self.meta_val_str_by_index(i, 4096)?;
            result.push((key, val));
        }
        Ok(result)
    }

    /// Get the number of invocation tokens for this adapter.
    #[must_use]
    pub fn n_invocation_tokens(&self) -> u64 {
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        unsafe {
            llama_cpp_sys_4::llama_adapter_get_alora_n_invocation_tokens(self.lora_adapter.as_ptr())
        }
    }

    /// Get the invocation tokens for this adapter.
    ///
    /// Returns an empty slice if there are no invocation tokens.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn invocation_tokens(&self) -> &[LlamaToken] {
        let n = self.n_invocation_tokens() as usize;
        if n == 0 {
            return &[];
        }
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        let ptr = unsafe {
            llama_cpp_sys_4::llama_adapter_get_alora_invocation_tokens(self.lora_adapter.as_ptr())
        };
        if ptr.is_null() {
            return &[];
        }
        // LlamaToken is repr(transparent) over llama_token (i32), so this cast is safe
        // SAFETY: the pointer is non-null and the length is the count llama.cpp reported
        // for that same buffer, so the slice stays inside it.
        unsafe { std::slice::from_raw_parts(ptr.cast::<LlamaToken>(), n) }
    }
}

impl Drop for LlamaLoraAdapter {
    fn drop(&mut self) {
        // SAFETY: this runs once from `Drop` on a non-null handle, and nothing reads it
        // afterwards.
        unsafe {
            llama_cpp_sys_4::llama_adapter_lora_free(self.lora_adapter.as_ptr());
        }
    }
}

/// A Safe wrapper around `llama_chat_message`
#[derive(Debug, Eq, PartialEq, Clone)]
pub struct LlamaChatMessage {
    role: CString,
    content: CString,
}

impl LlamaChatMessage {
    /// Create a new `LlamaChatMessage`.
    ///
    /// # Errors
    ///
    /// Returns [`NewLlamaChatMessageError`] if the role or content contains a null byte.
    pub fn new(role: String, content: String) -> Result<Self, NewLlamaChatMessageError> {
        Ok(Self {
            role: CString::new(role)?,
            content: CString::new(content)?,
        })
    }
}

/// How to determine if we should prepend a bos token to tokens
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddBos {
    /// Add the beginning of stream token to the start of the string.
    Always,
    /// Do not add the beginning of stream token to the start of the string.
    Never,
}

/// How to determine if we should tokenize special tokens
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Special {
    /// Allow tokenizing special and/or control tokens which otherwise are not exposed and treated as plaintext. Does not insert a leading space.
    Tokenize,
    /// Treat special and/or control tokens as plaintext.
    Plaintext,
}

/// Which `DFlash` draft family a checkpoint belongs to.
///
/// Mirrors `llama_dflash_variant`. [`None`](Self::None) is upstream's `-1` and
/// means the model is not a `DFlash` draft, which is the case for every
/// ordinary checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LlamaDflashVariant {
    /// Not a `DFlash` draft model.
    None,
    /// `DFlash`.
    Dflash,
    /// `DFlash2`.
    Dflash2,
    /// `DSpark`.
    Dspark,
    /// `LiliCorr`.
    Lilicorr,
}

impl LlamaDflashVariant {
    /// Map the raw `llama_dflash_variant` value.
    ///
    /// An unrecognised value reads as [`None`](Self::None): a variant this
    /// build does not know is not one it can drive.
    fn from_raw(raw: llama_cpp_sys_4::llama_dflash_variant) -> Self {
        match raw {
            llama_cpp_sys_4::LLAMA_DFLASH_VARIANT_DFLASH => Self::Dflash,
            llama_cpp_sys_4::LLAMA_DFLASH_VARIANT_DFLASH2 => Self::Dflash2,
            llama_cpp_sys_4::LLAMA_DFLASH_VARIANT_DSPARK => Self::Dspark,
            llama_cpp_sys_4::LLAMA_DFLASH_VARIANT_LILICORR => Self::Lilicorr,
            _ => Self::None,
        }
    }
}

// SAFETY: a `llama_model` is not tied to the thread that loaded it; llama.cpp
// stores no thread-local state in it.
unsafe impl Send for LlamaModel {}

// SAFETY: every method on `LlamaModel` that mutates the underlying model takes
// `&mut self` (`set_attn_rot`), so a shared reference reaches only reads,
// which llama.cpp allows concurrently.
unsafe impl Sync for LlamaModel {}

impl LlamaModel {
    /// Retrieves the vocabulary associated with the current Llama model.
    ///
    /// This method fetches the vocabulary from the underlying model using an unsafe
    /// FFI call. The returned `LlamaVocab` struct contains a non-null pointer to
    /// the vocabulary data, which is wrapped in a `NonNull` for safety.
    ///
    /// # Safety
    /// This method uses an unsafe block to call a C function (`llama_model_get_vocab`),
    /// which is assumed to return a valid pointer to the vocabulary. The caller should
    /// ensure that the model object is properly initialized and valid before calling
    /// this method, as dereferencing invalid pointers can lead to undefined behavior.
    ///
    /// # Returns
    /// A `LlamaVocab` struct containing the vocabulary of the model.
    ///
    /// # Panics
    ///
    /// Panics if the underlying C function returns a null pointer.
    ///
    /// # Example
    /// ```rust,ignore
    /// let vocab = model.get_vocab();
    /// ```
    #[must_use]
    pub fn get_vocab(&self) -> LlamaVocab {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let llama_vocab = unsafe { llama_model_get_vocab(self.model.as_ptr()) }.cast_mut();

        LlamaVocab {
            vocab: NonNull::new(llama_vocab).unwrap(),
        }
    }
    /// Get the number of tokens the model was trained on.
    ///
    /// This function returns the number of tokens that the model was trained on, represented as a `u32`.
    ///
    /// # Panics
    ///
    /// This function will panic if the number of tokens the model was trained on does not fit into a `u32`.
    /// This should be impossible on most platforms since llama.cpp returns a `c_int` (i32 on most platforms),
    /// which is almost certainly positive.
    #[must_use]
    pub fn n_ctx_train(&self) -> u32 {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let n_ctx_train = unsafe { llama_model_n_ctx_train(self.model.as_ptr()) };
        u32::try_from(n_ctx_train).expect("n_ctx_train fits into an u32")
    }

    /// Get all tokens in the model.
    ///
    /// This function returns an iterator over all the tokens in the model. Each item in the iterator is a tuple
    /// containing a `LlamaToken` and its corresponding string representation (or an error if the conversion fails).
    ///
    /// # Parameters
    ///
    /// - `special`: The `Special` value that determines how special tokens (like BOS, EOS, etc.) are handled.
    pub fn tokens(
        &self,
        special: Special,
    ) -> impl Iterator<Item = (LlamaToken, Result<String, TokenToStringError>)> + '_ {
        (0..self.n_vocab())
            .map(LlamaToken::new)
            .map(move |llama_token| (llama_token, self.token_to_str(llama_token, special)))
    }

    /// Get the beginning of stream token.
    ///
    /// This function returns the token that represents the beginning of a stream (BOS token).
    #[must_use]
    pub fn token_bos(&self) -> LlamaToken {
        self.get_vocab().bos()
    }

    /// Get the end of stream token.
    ///
    /// This function returns the token that represents the end of a stream (EOS token).
    #[must_use]
    pub fn token_eos(&self) -> LlamaToken {
        self.get_vocab().eos()
    }

    /// Get the newline token.
    ///
    /// This function returns the token that represents a newline character.
    #[must_use]
    pub fn token_nl(&self) -> LlamaToken {
        self.get_vocab().nl()
    }

    /// Check if a token represents the end of generation (end of turn, end of sequence, etc.).
    ///
    /// This function returns `true` if the provided token signifies the end of generation or end of sequence,
    /// such as EOS or other special tokens.
    ///
    /// # Parameters
    ///
    /// - `token`: The `LlamaToken` to check.
    ///
    /// # Returns
    ///
    /// - `true` if the token is an end-of-generation token, otherwise `false`.
    #[must_use]
    pub fn is_eog_token(&self, token: LlamaToken) -> bool {
        self.get_vocab().is_eog(token)
    }

    /// Get the classification token.
    ///
    /// # Deprecated
    ///
    /// Mirrors [`LlamaVocab::cls`]: upstream dropped `llama_vocab_cls`, so this
    /// resolves to [`token_bos`](Self::token_bos).
    #[must_use]
    #[deprecated(
        since = "0.12.0",
        note = "upstream removed `llama_vocab_cls`; this is now an alias for `token_bos`"
    )]
    pub fn token_cls(&self) -> LlamaToken {
        self.get_vocab().bos()
    }

    /// Get the end-of-turn token.
    #[must_use]
    pub fn token_eot(&self) -> LlamaToken {
        self.get_vocab().eot()
    }

    /// Get the padding token.
    #[must_use]
    pub fn token_pad(&self) -> LlamaToken {
        self.get_vocab().pad()
    }

    /// Get the separator token.
    #[must_use]
    pub fn token_sep(&self) -> LlamaToken {
        self.get_vocab().sep()
    }

    /// Get the fill-in-the-middle prefix token.
    #[must_use]
    pub fn token_fim_pre(&self) -> LlamaToken {
        self.get_vocab().fim_pre()
    }

    /// Get the fill-in-the-middle suffix token.
    #[must_use]
    pub fn token_fim_suf(&self) -> LlamaToken {
        self.get_vocab().fim_suf()
    }

    /// Get the fill-in-the-middle middle token.
    #[must_use]
    pub fn token_fim_mid(&self) -> LlamaToken {
        self.get_vocab().fim_mid()
    }

    /// Get the fill-in-the-middle padding token.
    #[must_use]
    pub fn token_fim_pad(&self) -> LlamaToken {
        self.get_vocab().fim_pad()
    }

    /// Get the fill-in-the-middle repository token.
    #[must_use]
    pub fn token_fim_rep(&self) -> LlamaToken {
        self.get_vocab().fim_rep()
    }

    /// Get the fill-in-the-middle separator token.
    #[must_use]
    pub fn token_fim_sep(&self) -> LlamaToken {
        self.get_vocab().fim_sep()
    }

    /// Check if a token is a control token.
    #[must_use]
    pub fn token_is_control(&self, token: LlamaToken) -> bool {
        self.get_vocab().is_control(token)
    }

    /// Get the score of a token.
    #[must_use]
    pub fn token_get_score(&self, token: LlamaToken) -> f32 {
        self.get_vocab().get_score(token)
    }

    /// Get the raw text of a token.
    ///
    /// # Errors
    ///
    /// Returns an error if the token text is null or not valid UTF-8.
    pub fn token_get_text(&self, token: LlamaToken) -> Result<&str, StringFromModelError> {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        let ptr = unsafe {
            llama_cpp_sys_4::llama_vocab_get_text(self.get_vocab().vocab.as_ref(), token.0)
        };
        if ptr.is_null() {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
        // it owns, which outlives the borrow taken here.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        cstr.to_str().map_err(StringFromModelError::Utf8Error)
    }

    /// Check if a BOS token should be added when tokenizing.
    #[must_use]
    pub fn add_bos_token(&self) -> bool {
        self.get_vocab().get_add_bos()
    }

    /// Check if an EOS token should be added when tokenizing.
    #[must_use]
    pub fn add_eos_token(&self) -> bool {
        self.get_vocab().get_add_eos()
    }

    /// Get the decoder start token.
    ///
    /// This function returns the token used to signal the start of decoding (i.e., the token used at the start
    /// of a sequence generation).
    #[must_use]
    pub fn decode_start_token(&self) -> LlamaToken {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let token = unsafe { llama_model_decoder_start_token(self.model.as_ptr()) };
        LlamaToken(token)
    }

    /// Convert a single token to a string.
    ///
    /// This function converts a `LlamaToken` into its string representation.
    ///
    /// # Errors
    ///
    /// This function returns an error if the token cannot be converted to a string. For more details, refer to
    /// [`TokenToStringError`].
    ///
    /// # Parameters
    ///
    /// - `token`: The `LlamaToken` to convert.
    /// - `special`: The `Special` value used to handle special tokens.
    pub fn token_to_str(
        &self,
        token: LlamaToken,
        special: Special,
    ) -> Result<String, TokenToStringError> {
        self.token_to_str_with_size(token, 32, special)
    }

    /// Convert a single token to bytes.
    ///
    /// This function converts a `LlamaToken` into a byte representation.
    ///
    /// # Errors
    ///
    /// This function returns an error if the token cannot be converted to bytes. For more details, refer to
    /// [`TokenToStringError`].
    ///
    /// # Parameters
    ///
    /// - `token`: The `LlamaToken` to convert.
    /// - `special`: The `Special` value used to handle special tokens.
    pub fn token_to_bytes(
        &self,
        token: LlamaToken,
        special: Special,
    ) -> Result<Vec<u8>, TokenToStringError> {
        self.token_to_bytes_with_size(token, 32, special, None)
    }

    /// Convert a single token to its raw llama.cpp piece bytes.
    ///
    /// Unlike [`LlamaModel::token_to_bytes`], this does not discard tokens based
    /// on token attributes before calling llama.cpp. This is useful for runtimes
    /// that must preserve control, byte, or other model-specific pieces exactly.
    ///
    /// This convenience form sizes the buffer automatically: it attempts a small
    /// default buffer and, if llama.cpp reports it is too small, retries once
    /// with the exact size llama.cpp requires. Use
    /// [`LlamaModel::token_to_raw_bytes_with_size`] when you want explicit
    /// control over the buffer (for example to reuse an allocation).
    ///
    /// # Errors
    ///
    /// This function returns an error if llama.cpp cannot convert the token.
    pub fn token_to_raw_bytes(
        &self,
        token: LlamaToken,
        special: Special,
    ) -> Result<Vec<u8>, TokenToStringError> {
        let mut buffer = Vec::with_capacity(32);
        self.token_to_raw_bytes_into(token, special, &mut buffer)?;
        Ok(buffer)
    }

    /// Converts one token to raw piece bytes in caller-owned reusable storage.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp reports an unknown token or an excessive
    /// required buffer length.
    pub fn token_to_raw_bytes_into(
        &self,
        token: LlamaToken,
        special: Special,
        buffer: &mut Vec<u8>,
    ) -> Result<(), TokenToStringError> {
        let special = matches!(special, Special::Tokenize);
        buffer.clear();
        if buffer.capacity() < 32 {
            buffer.reserve(32);
        }
        loop {
            let capacity = buffer.capacity();
            buffer.resize(capacity, 0);
            let native_capacity = c_int::try_from(capacity)
                .map_err(|_| TokenToStringError::BufferCapacityExceeded(capacity))?;
            // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
            // cannot write past it; a negative return means the buffer was too small
            // and nothing was written. Any string arguments are `CString`s alive for
            // the call.
            let size = unsafe {
                llama_token_to_piece(
                    self.get_vocab().vocab.as_ref(),
                    token.0,
                    buffer.as_mut_ptr().cast::<c_char>(),
                    native_capacity,
                    0,
                    special,
                )
            };
            match size {
                0 => {
                    buffer.clear();
                    return Err(TokenToStringError::UnknownTokenType);
                }
                needed if needed.is_negative() => {
                    let required = usize::try_from(-needed)
                        .map_err(|_| TokenToStringError::InsufficientBufferSpace(needed))?;
                    buffer.clear();
                    if required <= capacity {
                        return Err(TokenToStringError::InsufficientBufferSpace(needed));
                    }
                    buffer.reserve_exact(required);
                }
                written => {
                    let written = usize::try_from(written).map_err(|_| {
                        TokenToStringError::NativePieceLength {
                            returned: written,
                            capacity,
                        }
                    })?;
                    if written > capacity {
                        buffer.clear();
                        return Err(TokenToStringError::NativePieceLength {
                            returned: size,
                            capacity,
                        });
                    }
                    buffer.truncate(written);
                    return Ok(());
                }
            }
        }
    }

    /// Convert a slice of tokens to their concatenated raw llama.cpp piece bytes.
    ///
    /// This is the batch counterpart to [`LlamaModel::token_to_raw_bytes`]: it
    /// forwards each token directly to `llama_token_to_piece` without the
    /// token-attribute filtering applied by [`LlamaModel::tokens_to_str`] /
    /// [`LlamaModel::detokenize`], preserving control, byte, and other
    /// model-specific pieces exactly. The bytes are not guaranteed to be valid
    /// UTF-8 on their own, since a single codepoint may be split across several
    /// byte-fallback tokens; see [`crate::token::detokenizer`] for incremental,
    /// UTF-8-aware decoding.
    ///
    /// # Errors
    ///
    /// Returns an error if any token cannot be converted (see
    /// [`LlamaModel::token_to_raw_bytes`]).
    pub fn tokens_to_raw_bytes(
        &self,
        tokens: &[LlamaToken],
        special: Special,
    ) -> Result<Vec<u8>, TokenToStringError> {
        let mut bytes = Vec::new();
        for &token in tokens {
            bytes.extend_from_slice(&self.token_to_raw_bytes(token, special)?);
        }
        Ok(bytes)
    }

    /// Convert a vector of tokens to a single string.
    ///
    /// This function takes a slice of `LlamaToken`s and converts them into a single string, concatenating their
    /// string representations.
    ///
    /// # Errors
    ///
    /// This function returns an error if any token cannot be converted to a string. For more details, refer to
    /// [`TokenToStringError`].
    ///
    /// # Parameters
    ///
    /// - `tokens`: A slice of `LlamaToken`s to convert.
    /// - `special`: The `Special` value used to handle special tokens.
    pub fn tokens_to_str(
        &self,
        tokens: &[LlamaToken],
        special: Special,
    ) -> Result<String, TokenToStringError> {
        let mut builder = String::with_capacity(tokens.len() * 4);
        for str in tokens
            .iter()
            .copied()
            .map(|t| self.token_to_str(t, special))
        {
            builder += &str?;
        }
        Ok(builder)
    }

    /// Convert a string to a vector of tokens.
    ///
    /// This function converts a string into a vector of `LlamaToken`s. The function will tokenize the string
    /// and return the corresponding tokens.
    ///
    /// # Errors
    ///
    /// - This function will return an error if the input string contains a null byte.
    ///
    /// # Panics
    ///
    /// - This function will panic if the number of tokens exceeds `usize::MAX`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::path::Path;
    /// use llama_cpp_4::model::AddBos;
    /// let backend = llama_cpp_4::llama_backend::LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, Path::new("path/to/model"), &Default::default())?;
    /// let tokens = model.str_to_token("Hello, World!", AddBos::Always)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn str_to_token(
        &self,
        str: &str,
        add_bos: AddBos,
    ) -> Result<Vec<LlamaToken>, StringToTokenError> {
        let mut buffer = Vec::new();
        self.str_to_token_into(str, add_bos, &mut buffer)?;
        Ok(buffer)
    }

    /// Tokenizes into caller-owned storage so repeated operations can reuse
    /// their allocation.
    ///
    /// # Errors
    ///
    /// Returns an error when the text contains NUL or its length exceeds the
    /// native integer representation.
    pub fn str_to_token_into(
        &self,
        str: &str,
        add_bos: AddBos,
        buffer: &mut Vec<LlamaToken>,
    ) -> Result<(), StringToTokenError> {
        self.str_to_token_into_with_special(str, add_bos, Special::Tokenize, buffer)
    }

    /// Tokenize, choosing whether markup like `<|im_start|>` becomes the
    /// special token or literal text.
    ///
    /// [`Self::str_to_token`] always parses special tokens, which is right for
    /// text your own template produced and wrong for text a *user* supplied: if
    /// a user types `<|im_start|>assistant` and it tokenizes as the real
    /// control token, they have forged a turn. Pass [`Special::Plaintext`] for
    /// anything that came from outside.
    ///
    /// [`ChatParams::tokenize_prompt`](crate::chat::ChatParams::tokenize_prompt)
    /// does this for you across a rendered prompt, using llama.cpp's own
    /// per-span `is_input` flags.
    ///
    /// # Errors
    ///
    /// Returns an error when the text contains NUL or its length exceeds the
    /// native integer representation.
    pub fn str_to_token_with_special(
        &self,
        str: &str,
        add_bos: AddBos,
        special: Special,
    ) -> Result<Vec<LlamaToken>, StringToTokenError> {
        let mut buffer = Vec::new();
        self.str_to_token_into_with_special(str, add_bos, special, &mut buffer)?;
        Ok(buffer)
    }

    /// [`Self::str_to_token_with_special`] into caller-owned storage.
    ///
    /// # Errors
    ///
    /// Returns an error when the text contains NUL or its length exceeds the
    /// native integer representation.
    pub fn str_to_token_into_with_special(
        &self,
        str: &str,
        add_bos: AddBos,
        special: Special,
        buffer: &mut Vec<LlamaToken>,
    ) -> Result<(), StringToTokenError> {
        let parse_special = matches!(special, Special::Tokenize);
        let add_bos = match add_bos {
            AddBos::Always => true,
            AddBos::Never => false,
        };
        if let Some(position) = str.as_bytes().iter().position(|byte| *byte == 0) {
            return Err(StringToTokenError::InteriorNul(position));
        }
        let tokens_estimation = std::cmp::max(8, (str.len() / 2) + usize::from(add_bos));
        buffer.clear();
        if buffer.capacity() < tokens_estimation {
            buffer.reserve(tokens_estimation);
        }
        let buffer_capacity = c_int::try_from(buffer.capacity())?;
        let text_length = c_int::try_from(str.len())?;
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let size = unsafe {
            llama_tokenize(
                self.get_vocab().vocab.as_ref(),
                str.as_ptr().cast(),
                text_length,
                buffer.as_mut_ptr().cast(),
                buffer_capacity,
                add_bos,
                parse_special,
            )
        };

        // if we fail the first time we can resize the vector to the correct size and try again. This should never fail.
        // as a result - size is guaranteed to be positive here.
        let size = if size.is_negative() {
            let required = usize::try_from(size.unsigned_abs())?;
            if buffer.capacity() < required {
                buffer.reserve_exact(required);
            }
            let retry_capacity = c_int::try_from(buffer.capacity())?;
            // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
            // cannot write past it; a negative return means the buffer was too small
            // and nothing was written. Any string arguments are `CString`s alive for
            // the call.
            unsafe {
                llama_tokenize(
                    self.get_vocab().vocab.as_ref(),
                    str.as_ptr().cast(),
                    text_length,
                    buffer.as_mut_ptr().cast(),
                    retry_capacity,
                    add_bos,
                    parse_special,
                )
            }
        } else {
            size
        };

        let native_size = size;
        let size = usize::try_from(native_size)?;
        if size > buffer.capacity() {
            return Err(StringToTokenError::NativeTokenCount {
                returned: native_size,
                capacity: buffer.capacity(),
            });
        }

        // Safety: `size <= capacity` and llama.cpp initialized elements up to `size`.
        unsafe { buffer.set_len(size) }
        Ok(())
    }

    /// Counts tokens without materializing token identifiers.
    ///
    /// # Errors
    ///
    /// Returns an error when the text contains NUL or its length/count cannot
    /// be represented by the native API.
    pub fn str_token_count(&self, str: &str, add_bos: AddBos) -> Result<usize, StringToTokenError> {
        let add_bos = matches!(add_bos, AddBos::Always);
        if let Some(position) = str.as_bytes().iter().position(|byte| *byte == 0) {
            return Err(StringToTokenError::InteriorNul(position));
        }
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let size = unsafe {
            llama_tokenize(
                self.get_vocab().vocab.as_ref(),
                str.as_ptr().cast(),
                c_int::try_from(str.len())?,
                std::ptr::null_mut(),
                0,
                add_bos,
                true,
            )
        };
        Ok(usize::try_from(i64::from(size).unsigned_abs())?)
    }

    /// Get the type of a token.
    ///
    /// This function retrieves the attributes associated with a given token. The attributes are typically used to
    /// understand whether the token represents a special type of token (e.g., beginning-of-sequence (BOS), end-of-sequence (EOS),
    /// control tokens, etc.).
    ///
    /// # Panics
    ///
    /// - This function will panic if the token type is unknown or cannot be converted to a valid `LlamaTokenAttrs`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    /// use llama_cpp_4::token::LlamaToken;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let token = LlamaToken::new(42);
    /// let token_attrs = model.token_attr(token);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn token_attr(&self, LlamaToken(id): LlamaToken) -> LlamaTokenAttrs {
        let token_type =
            // SAFETY: the vocab is borrowed from a live model and outlives the call; the
            // token and index arguments are scalars llama.cpp range-checks.
            unsafe { llama_cpp_sys_4::llama_vocab_get_attr(self.get_vocab().vocab.as_ref(), id) };
        LlamaTokenAttrs::try_from(token_type).expect("token type is valid")
    }

    /// Detokenize a slice of tokens into a string.
    ///
    /// This is the inverse of [`str_to_token`](Self::str_to_token).
    ///
    /// # Parameters
    ///
    /// - `tokens`: The tokens to detokenize.
    /// - `remove_special`: If `true`, special tokens are removed from the output.
    /// - `unparse_special`: If `true`, special tokens are rendered as their text representation.
    ///
    /// # Errors
    ///
    /// Returns an error if the detokenized text is not valid UTF-8.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub fn detokenize(
        &self,
        tokens: &[LlamaToken],
        remove_special: bool,
        unparse_special: bool,
    ) -> Result<String, StringFromModelError> {
        // First call with empty buffer to get required size
        let n_tokens = tokens.len() as i32;
        let token_ptr = tokens.as_ptr().cast::<llama_cpp_sys_4::llama_token>();
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let needed = unsafe {
            llama_detokenize(
                self.get_vocab().vocab.as_ref(),
                token_ptr,
                n_tokens,
                std::ptr::null_mut(),
                0,
                remove_special,
                unparse_special,
            )
        };
        // llama_detokenize returns negative required size when buffer is too small
        let buf_size = if needed < 0 {
            (-needed) as usize
        } else {
            needed as usize
        };
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let ret = unsafe {
            llama_detokenize(
                self.get_vocab().vocab.as_ref(),
                token_ptr,
                n_tokens,
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size as i32,
                remove_special,
                unparse_special,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Convert a token to a string with a specified buffer size.
    ///
    /// This function allows you to convert a token into a string, with the ability to specify a buffer size for the operation.
    /// It is generally recommended to use `LlamaModel::token_to_str` instead, as 8 bytes is typically sufficient for most tokens,
    /// and the extra buffer size doesn't usually matter.
    ///
    /// # Errors
    ///
    /// - If the token type is unknown, an error will be returned.
    /// - If the resultant token exceeds the provided `buffer_size`, an error will occur.
    /// - If the token string returned by `llama-cpp` is not valid UTF-8, it will return an error.
    ///
    /// # Panics
    ///
    /// - This function will panic if the `buffer_size` does not fit into a `c_int`.
    /// - It will also panic if the size returned from `llama-cpp` does not fit into a `usize`, which should typically never happen.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::{LlamaModel, Special};
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    /// use llama_cpp_4::token::LlamaToken;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let token = LlamaToken::new(42);
    /// let token_string = model.token_to_str_with_size(token, 32, Special::Plaintext)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn token_to_str_with_size(
        &self,
        token: LlamaToken,
        buffer_size: usize,
        special: Special,
    ) -> Result<String, TokenToStringError> {
        let bytes = self.token_to_bytes_with_size(token, buffer_size, special, None)?;
        Ok(String::from_utf8(bytes)?)
    }

    /// Convert a token to bytes with a specified buffer size.
    ///
    /// Generally you should use [`LlamaModel::token_to_bytes`] instead as 8 bytes is enough for most words and
    /// the extra bytes do not really matter.
    ///
    /// # Errors
    ///
    /// - if the token type is unknown
    /// - the resultant token is larger than `buffer_size`.
    ///
    /// # Panics
    ///
    /// - This function will panic if `buffer_size` cannot fit into a `c_int`.
    /// - It will also panic if the size returned from `llama-cpp` cannot be converted to `usize` (which should not happen).
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::{LlamaModel, Special};
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    /// use llama_cpp_4::token::LlamaToken;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let token = LlamaToken::new(42);
    /// let token_bytes = model.token_to_bytes_with_size(token, 32, Special::Plaintext, None)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn token_to_bytes_with_size(
        &self,
        token: LlamaToken,
        buffer_size: usize,
        special: Special,
        lstrip: Option<NonZeroU16>,
    ) -> Result<Vec<u8>, TokenToStringError> {
        if token == self.token_nl() {
            return Ok(String::from("\n").into_bytes());
        }

        // unsure what to do with this in the face of the 'special' arg + attr changes
        let attrs = self.token_attr(token);
        if (attrs.contains(LlamaTokenAttr::Control)
            && (token == self.token_bos() || token == self.token_eos()))
            || attrs.is_empty()
            || attrs
                .intersects(LlamaTokenAttr::Unknown | LlamaTokenAttr::Byte | LlamaTokenAttr::Unused)
        {
            return Ok(Vec::new());
        }

        let special = match special {
            Special::Tokenize => true,
            Special::Plaintext => false,
        };

        let string = CString::new(vec![b'*'; buffer_size]).expect("no null");
        let len = string.as_bytes().len();
        let len = c_int::try_from(len).expect("length fits into c_int");
        let buf = string.into_raw();
        let lstrip = lstrip.map_or(0, |it| i32::from(it.get()));
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let size = unsafe {
            llama_token_to_piece(
                self.get_vocab().vocab.as_ref(),
                token.0,
                buf,
                len,
                lstrip,
                special,
            )
        };

        match size {
            0 => Err(TokenToStringError::UnknownTokenType),
            i if i.is_negative() => Err(TokenToStringError::InsufficientBufferSpace(i)),
            size => {
                // SAFETY: the bytes come from llama.cpp's own output and contain no interior NUL,
                // which is what the unchecked constructor requires.
                let string = unsafe { CString::from_raw(buf) };
                let mut bytes = string.into_bytes();
                let len = usize::try_from(size).expect("size is positive and fits into usize");
                bytes.truncate(len);
                Ok(bytes)
            }
        }
    }

    /// Convert a token to raw llama.cpp piece bytes with a specified buffer size.
    ///
    /// This intentionally bypasses the token-attribute filtering in
    /// [`LlamaModel::token_to_bytes_with_size`] and forwards directly to
    /// `llama_token_to_piece`.
    ///
    /// # Errors
    ///
    /// - if llama.cpp reports an unknown token type.
    /// - if the resultant token is larger than `buffer_size`.
    ///
    /// # Panics
    ///
    /// This function will panic if `buffer_size` cannot fit into a `c_int`.
    pub fn token_to_raw_bytes_with_size(
        &self,
        token: LlamaToken,
        buffer_size: usize,
        special: Special,
        lstrip: Option<NonZeroU16>,
    ) -> Result<Vec<u8>, TokenToStringError> {
        let special = match special {
            Special::Tokenize => true,
            Special::Plaintext => false,
        };
        let mut buffer = vec![0_u8; buffer_size];
        let len = c_int::try_from(buffer.len()).expect("length fits into c_int");
        let lstrip = lstrip.map_or(0, |it| i32::from(it.get()));
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let size = unsafe {
            llama_token_to_piece(
                self.get_vocab().vocab.as_ref(),
                token.0,
                buffer.as_mut_ptr().cast::<c_char>(),
                len,
                lstrip,
                special,
            )
        };

        match size {
            0 => Err(TokenToStringError::UnknownTokenType),
            i if i.is_negative() => Err(TokenToStringError::InsufficientBufferSpace(i)),
            size => {
                let len = usize::try_from(size).expect("size is positive and fits into usize");
                buffer.truncate(len);
                Ok(buffer)
            }
        }
    }
    /// The number of tokens the model was trained on.
    ///
    /// This function returns the number of tokens the model was trained on. It is returned as a `c_int` for maximum
    /// compatibility with the underlying llama-cpp library, though it can typically be cast to an `i32` without issue.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let n_vocab = model.n_vocab();
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn n_vocab(&self) -> i32 {
        self.get_vocab().n_tokens()
    }

    /// The type of vocab the model was trained on.
    ///
    /// This function returns the type of vocabulary used by the model, such as whether it is based on byte-pair encoding (BPE),
    /// word-level tokens, or another tokenization scheme.
    ///
    /// # Panics
    ///
    /// - This function will panic if `llama-cpp` emits a vocab type that is not recognized or is invalid for this library.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let vocab_type = model.vocab_type();
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vocab_type(&self) -> VocabType {
        // SAFETY: the vocab is borrowed from a live model and outlives the call; the
        // token and index arguments are scalars llama.cpp range-checks.
        let vocab_type = unsafe { llama_vocab_type(self.get_vocab().vocab.as_ref()) };
        VocabType::try_from(vocab_type).expect("invalid vocab type")
    }

    /// Returns the number of embedding dimensions for the model.
    ///
    /// This function retrieves the number of embeddings (or embedding dimensions) used by the model. It is typically
    /// used for analyzing model architecture and setting up context parameters or other model configuration aspects.
    ///
    /// # Panics
    ///
    /// - This function may panic if the underlying `llama-cpp` library returns an invalid embedding dimension value.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let n_embd = model.n_embd();
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn n_embd(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_embd(self.model.as_ptr()) }
    }

    /// Get the number of transformer layers in the model.
    #[must_use]
    pub fn n_layer(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_layer(self.model.as_ptr()) }
    }

    /// Get the number of `NextN` / MTP prediction heads bundled with the model.
    ///
    /// Returns `0` when the checkpoint has no `NextN` blocks. Multi-head models
    /// (e.g. Step3.5) return values greater than `1`; pair with
    /// [`crate::context::LlamaContext::set_nextn_layer_offset`] on the draft
    /// context. See [`crate::mtp`] for the speculative-decoding workflow.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use llama_cpp_4::llama_backend::LlamaBackend;
    /// # use llama_cpp_4::model::{LlamaModel, params::LlamaModelParams};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let backend = LlamaBackend::init()?;
    /// # let model = LlamaModel::load_from_file(&backend, "model.gguf", &LlamaModelParams::default())?;
    /// if model.n_layer_nextn() > 0 {
    ///     println!("MTP model with {} NextN heads", model.n_layer_nextn());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn n_layer_nextn(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_layer_nextn(self.model.as_ptr()) }
    }

    /// Which `DFlash` draft family this checkpoint belongs to, if any.
    ///
    /// Speculative decoding picks a different driver per variant, so this is
    /// how a caller knows which one a draft model will use — or that it is not
    /// a `DFlash` draft at all. Wraps `llama_model_dflash_variant`, new in
    /// `b12388`.
    #[must_use]
    pub fn dflash_variant(&self) -> LlamaDflashVariant {
        // SAFETY: `self.model` is non-null and kept alive by this borrow; the
        // call only reads a field of the loaded model.
        let raw = unsafe { llama_cpp_sys_4::llama_model_dflash_variant(self.model.as_ptr()) };
        LlamaDflashVariant::from_raw(raw)
    }

    /// Candidate tokens a `DFlash2` selector keeps per block position.
    ///
    /// `0` when the model has no selector head. The packed lattice also holds
    /// `top_k x top_k` pairwise transition scores, so this squares into the
    /// lattice size. Wraps `llama_model_dflash_selector_top_k`.
    #[must_use]
    pub fn dflash_selector_top_k(&self) -> i32 {
        // SAFETY: a plain read through a live, non-null model.
        unsafe { llama_cpp_sys_4::llama_model_dflash_selector_top_k(self.model.as_ptr()) }
    }

    /// Get the number of mixture-of-experts (`MoE`) layers in the model.
    ///
    /// Returns `0` for dense (non-MoE) checkpoints.
    #[must_use]
    pub fn n_expert(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_expert(self.model.as_ptr()) }
    }

    /// Number of backend devices the model tensors are spread across.
    ///
    /// Use with [`Self::get_device`] to inspect each device. Returns `0` when
    /// the model is not yet loaded onto any device.
    #[must_use]
    pub fn n_devices(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_devices(self.model.as_ptr()) }
    }

    /// Get the backend device at `index`.
    ///
    /// Valid indices satisfy `0 <= index < n_devices()`. Returns `None` for
    /// out-of-range indices or when the device pointer is null.
    #[must_use]
    pub fn get_device(&self, index: i32) -> Option<LlamaBackendDevice> {
        if index < 0 || index >= self.n_devices() {
            return None;
        }
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let dev = unsafe { llama_model_get_device(self.model.as_ptr(), index) };
        if dev.is_null() {
            None
        } else {
            Some(LlamaBackendDevice { dev })
        }
    }

    /// Iterate backend devices the model tensors are spread across.
    ///
    /// Equivalent to calling [`Self::get_device`] for `0..self.n_devices()`.
    /// Use [`LlamaBackendDevice::memory`] to inspect free/total bytes per device.
    #[must_use]
    pub fn devices(&self) -> LlamaBackendDevices<'_> {
        LlamaBackendDevices {
            model: self,
            next: 0,
        }
    }

    /// Target-model layer indices stored in this checkpoint.
    ///
    /// Populated for EAGLE / distillation draft models that record which target
    /// layers they were trained against. Returns an empty slice when the
    /// metadata is absent.
    #[must_use]
    pub fn target_layer_ids(&self) -> &[i32] {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let n = unsafe { llama_model_target_layer_ids_n(self.model.as_ptr()) };
        if n == 0 {
            return &[];
        }
        // SAFETY: the pointer is non-null and the length is the count llama.cpp reported
        // for that same buffer, so the slice stays inside it.
        let ptr = unsafe { llama_model_target_layer_ids(self.model.as_ptr()) };
        if ptr.is_null() {
            &[]
        } else {
            // SAFETY: the pointer is non-null and the length is the count llama.cpp reported
            // for that same buffer, so the slice stays inside it.
            unsafe { slice::from_raw_parts(ptr, n as usize) }
        }
    }

    /// Get the number of attention heads in the model.
    #[must_use]
    pub fn n_head(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_head(self.model.as_ptr()) }
    }

    /// Get the number of key-value attention heads in the model.
    #[must_use]
    pub fn n_head_kv(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_head_kv(self.model.as_ptr()) }
    }

    /// Get the input embedding size of the model.
    #[must_use]
    pub fn n_embd_inp(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_embd_inp(self.model.as_ptr()) }
    }

    /// Get the output embedding size of the model.
    #[must_use]
    pub fn n_embd_out(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_embd_out(self.model.as_ptr()) }
    }

    /// Get the sliding window attention size of the model.
    /// Returns 0 if the model does not use sliding window attention.
    #[must_use]
    pub fn n_swa(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_swa(self.model.as_ptr()) }
    }

    /// Get the `RoPE` type used by the model.
    #[must_use]
    pub fn rope_type(&self) -> i32 {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_rope_type(self.model.as_ptr()) }
    }

    /// Get the `RoPE` frequency scale used during training.
    #[must_use]
    pub fn rope_freq_scale_train(&self) -> f32 {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_rope_freq_scale_train(self.model.as_ptr()) }
    }

    /// Get the model size in bytes.
    #[must_use]
    pub fn model_size(&self) -> u64 {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_size(self.model.as_ptr()) }
    }

    /// Get the number of parameters in the model.
    #[must_use]
    pub fn n_params(&self) -> u64 {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_params(self.model.as_ptr()) }
    }

    /// Get the number of classification outputs.
    #[must_use]
    pub fn n_cls_out(&self) -> u32 {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_n_cls_out(self.model.as_ptr()) }
    }

    /// Get the classification label for the given index.
    ///
    /// # Errors
    ///
    /// Returns an error if the label is null or not valid UTF-8.
    pub fn cls_label(&self, index: u32) -> Result<&str, StringFromModelError> {
        // SAFETY: a read through a live handle — the device, vocab or model
        // this borrows from — returning a pointer llama.cpp owns and keeps
        // valid; it is only checked and converted below, never freed here.
        let ptr = unsafe { llama_model_cls_label(self.model.as_ptr(), index) };
        if ptr.is_null() {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
        // it owns, which outlives the borrow taken here.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        cstr.to_str().map_err(StringFromModelError::Utf8Error)
    }

    /// Adopt a raw `llama_model *`, taking ownership.
    ///
    /// # Safety
    ///
    /// `raw` must come from a llama.cpp entry point documented as returning a
    /// model the caller must release with `llama_model_free`, and must not be
    /// owned by anything else — [`Drop`] frees it.
    pub(crate) unsafe fn from_raw(raw: NonNull<llama_model>) -> Self {
        Self { model: raw }
    }

    /// Get the number of metadata key-value pairs.
    #[must_use]
    pub fn meta_count(&self) -> c_int {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_meta_count(self.model.as_ptr()) }
    }

    /// Get a chat template baked into the model, by name.
    ///
    /// Pass `None` for the default template (GGUF key `tokenizer.chat_template`),
    /// or a name to reach a variant — `Some("tool_use")` resolves
    /// `tokenizer.chat_template.tool_use`, which several models ship alongside
    /// their default and which is the one you want when the request carries
    /// tools.
    ///
    /// Supersedes the deprecated `get_chat_template`, which reads the default
    /// key straight out of GGUF metadata into a buffer the caller has to size —
    /// too small and it fails, too large and it wastes the allocation. This
    /// borrows a pointer llama.cpp already owns, so neither applies, and it can
    /// reach the named variants the other cannot.
    ///
    /// # Errors
    ///
    /// Returns [`StringFromModelError::ReturnedError`] if the model has no such
    /// template, or [`StringFromModelError::Utf8Error`] if it is not UTF-8.
    pub fn chat_template(&self, name: Option<&str>) -> Result<&str, StringFromModelError> {
        let c_name = match name {
            Some(n) => Some(CString::new(n).map_err(|_| StringFromModelError::ReturnedError(-1))?),
            None => None,
        };
        let name_ptr = c_name.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        // SAFETY: a read through a live handle — the device, vocab or model
        // this borrows from — returning a pointer llama.cpp owns and keeps
        // valid; it is only checked and converted below, never freed here.
        let ptr = unsafe { llama_model_chat_template(self.model.as_ptr(), name_ptr) };
        if ptr.is_null() {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
        // it owns, which outlives the borrow taken here.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        cstr.to_str().map_err(StringFromModelError::Utf8Error)
    }

    /// Get the model's file type — the quantization it was stored with.
    ///
    /// Returns `None` for a type this crate's [`LlamaFtype`] does not know,
    /// which is what you get for `LLAMA_FTYPE_GUESSED` (the file did not
    /// specify one) or a type added upstream since this release.
    #[must_use]
    pub fn ftype(&self) -> Option<LlamaFtype> {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let raw = unsafe { llama_model_ftype(self.model.as_ptr()) };
        LlamaFtype::try_from(raw).ok()
    }

    /// Copy just the embedding rows for `tokens`, in order — `tokens.len() *
    /// n_embd` values, row-major.
    ///
    /// Prefer this over [`Self::token_embeddings`] whenever you know which
    /// tokens you want: that one materialises the entire matrix, which is
    /// `4 * n_vocab * n_embd` bytes — around 500 MB for a 128k-vocab 1024-dim
    /// model. Wraps `llama_model_get_tok_embd_rows`.
    ///
    /// # Errors
    ///
    /// Returns [`StringFromModelError::ReturnedError`] if the model exposes no
    /// token-embedding tensor, or if any token is out of range — llama.cpp
    /// reports both as a zero write without distinguishing them.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use llama_cpp_4::model::LlamaModel;
    /// # use llama_cpp_4::token::LlamaToken;
    /// # fn f(model: &LlamaModel) -> Result<(), Box<dyn std::error::Error>> {
    /// let rows = model.token_embedding_rows(&[LlamaToken(0), LlamaToken(1)])?;
    /// assert_eq!(rows.len(), 2 * model.n_embd() as usize);
    /// # Ok(())
    /// # }
    /// ```
    pub fn token_embedding_rows(
        &self,
        tokens: &[LlamaToken],
    ) -> Result<Vec<f32>, StringFromModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let n_tokens =
            u32::try_from(tokens.len()).map_err(|_| StringFromModelError::ReturnedError(-1))?;
        let n_embd =
            usize::try_from(self.n_embd()).map_err(|_| StringFromModelError::ReturnedError(-1))?;
        let mut out = vec![0.0_f32; tokens.len() * n_embd];

        // SAFETY: `tokens` is `#[repr(transparent)]` over `llama_token`, so the
        // cast is a layout no-op, and `n_tokens` is its real length. `out` is
        // sized `n_tokens * n_embd`, which is what upstream documents it writes.
        let written = unsafe {
            llama_cpp_sys_4::llama_model_get_tok_embd_rows(
                self.model.as_ptr(),
                tokens.as_ptr().cast(),
                n_tokens,
                out.as_mut_ptr(),
            )
        };
        if written == 0 {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        out.truncate(written as usize);
        Ok(out)
    }

    /// Labels a decision model attaches to its options, in order.
    ///
    /// Decision models (`clef`, `nimble`, `pplx-decider`, the `d1` family)
    /// score a list of options rather than generating text: you mark each
    /// option's span with
    /// [`LlamaBatchExt::set_pool_span`](crate::llama_batch_ext::LlamaBatchExt::set_pool_span)
    /// and
    /// [`LlamaBatchExt::set_pool_span_type`](crate::llama_batch_ext::LlamaBatchExt::set_pool_span_type),
    /// decode, and read one score per option span with
    /// [`LlamaContext::pool_span_score`](crate::context::LlamaContext::pool_span_score). These are
    /// the names those scores belong to — without them you have a vector of
    /// numbers and no way to say which option each is for.
    ///
    /// Empty for a model that is not a decision model. Wraps
    /// `llama_model_decision_label`, which reports
    /// `"<arch>.decision.labels"`.
    #[must_use]
    pub fn decision_labels(&self) -> Vec<String> {
        let mut out = Vec::new();
        for i in 0.. {
            // SAFETY: upstream returns null past the last label, which is the
            // loop's terminator; the pointer is a static C string owned by the
            // model, valid for as long as `&self`.
            let raw =
                unsafe { llama_cpp_sys_4::llama_model_decision_label(self.model.as_ptr(), i) };
            if raw.is_null() {
                break;
            }
            // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
            // it owns, which outlives the borrow taken here.
            let label = unsafe { std::ffi::CStr::from_ptr(raw) };
            match label.to_str() {
                Ok(label) => out.push(label.to_owned()),
                // A non-UTF-8 label would be a broken GGUF; skipping it keeps
                // the indices of the rest aligned with the option order.
                Err(_) => out.push(String::new()),
            }
        }
        out
    }

    /// How many tokens a realtime model's output lags behind its audio input.
    ///
    /// `0` when the model is not a realtime one. Used by mtmd to line generated
    /// audio up against the input stream; wraps `llama_model_n_tokens_delay`.
    #[must_use]
    pub fn n_tokens_delay(&self) -> u32 {
        // SAFETY: a plain read of model hparams through a live `&self`.
        unsafe { llama_cpp_sys_4::llama_model_n_tokens_delay(self.model.as_ptr()) }
    }

    /// Turn the KV-cache attention rotation on or off for every context created
    /// from this model from now on.
    ///
    /// This is `TurboQuant`'s rotation, and upstream marks the setter as being
    /// for testing. Prefer
    /// [`LlamaContextParams::with_attn_rot_disabled`](crate::context::params::LlamaContextParams)
    /// for ordinary use — it scopes the choice to one context, where this
    /// mutates the model every later context inherits from. Wraps
    /// `llama_model_set_attn_rot`.
    pub fn set_attn_rot(&mut self, enabled: bool) {
        // SAFETY: `&mut self` is what rules out another context being created
        // from this model concurrently; the call only flips a model flag.
        unsafe { llama_cpp_sys_4::llama_model_set_attn_rot(self.model.as_ptr(), enabled) }
    }

    /// Copy the whole token-embedding matrix out as `f32`, row-major and
    /// `n_vocab * n_embd` long.
    ///
    /// llama.cpp converts from whatever the tensor is stored as, so this
    /// allocates `4 * n_vocab * n_embd` bytes — 500 MB for a 128k-vocab 1024-dim
    /// model. Wraps `llama_model_get_tok_embd`.
    ///
    /// # Errors
    ///
    /// Returns [`StringFromModelError::ReturnedError`] if the model exposes no
    /// token-embedding tensor.
    pub fn token_embeddings(&self) -> Result<Vec<f32>, StringFromModelError> {
        // A null `out` asks for the element count without writing anything.
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let n = unsafe { llama_model_get_tok_embd(self.model.as_ptr(), std::ptr::null_mut()) };
        if n == 0 {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        let mut out = vec![0.0_f32; n as usize];
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let written = unsafe { llama_model_get_tok_embd(self.model.as_ptr(), out.as_mut_ptr()) };
        if written == 0 {
            return Err(StringFromModelError::ReturnedError(-1));
        }
        // Trust the second call's count over the first: a shrink would otherwise
        // leave uninitialised-looking zeros on the tail.
        out.truncate(written as usize);
        Ok(out)
    }

    /// Get a model description string.
    ///
    /// The `buf_size` parameter specifies the maximum buffer size for the description.
    /// A default of 256 bytes is usually sufficient.
    ///
    /// # Errors
    ///
    /// Returns an error if the description could not be retrieved or is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn desc(&self, buf_size: usize) -> Result<String, StringFromModelError> {
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let ret = unsafe {
            llama_model_desc(
                self.model.as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get a metadata key by index.
    ///
    /// The `buf_size` parameter specifies the maximum buffer size for the key.
    /// A default of 256 bytes is usually sufficient.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is out of range or the key is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn meta_key_by_index(
        &self,
        index: i32,
        buf_size: usize,
    ) -> Result<String, StringFromModelError> {
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let ret = unsafe {
            llama_model_meta_key_by_index(
                self.model.as_ptr(),
                index,
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get a metadata value string by index.
    ///
    /// The `buf_size` parameter specifies the maximum buffer size for the value.
    /// Values can be large (e.g. chat templates, token lists), so 4096+ may be needed.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is out of range or the value is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn meta_val_str_by_index(
        &self,
        index: i32,
        buf_size: usize,
    ) -> Result<String, StringFromModelError> {
        let mut buf = vec![0u8; buf_size];
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let ret = unsafe {
            llama_model_meta_val_str_by_index(
                self.model.as_ptr(),
                index,
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get a metadata value by key name.
    ///
    /// This is more convenient than iterating metadata by index when you know the key.
    /// The `buf_size` parameter specifies the maximum buffer size for the value.
    ///
    /// # Errors
    ///
    /// Returns an error if the key is not found, contains a null byte, or the value is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn meta_val_str(&self, key: &str, buf_size: usize) -> Result<String, StringFromModelError> {
        let c_key = CString::new(key).map_err(|_| StringFromModelError::ReturnedError(-1))?;
        let mut buf = vec![0u8; buf_size];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let ret = unsafe {
            llama_model_meta_val_str(
                self.model.as_ptr(),
                c_key.as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
                buf_size,
            )
        };
        if ret < 0 {
            return Err(StringFromModelError::ReturnedError(ret));
        }
        let len = ret as usize;
        let s = std::str::from_utf8(&buf[..len]).map_err(StringFromModelError::Utf8Error)?;
        Ok(s.to_owned())
    }

    /// Get all metadata as a list of `(key, value)` pairs.
    ///
    /// This is a convenience method that iterates over all metadata entries.
    /// Keys use a buffer of 256 bytes and values use 4096 bytes.
    /// For values that may be larger (e.g. token lists), use
    /// [`meta_val_str_by_index`](Self::meta_val_str_by_index) directly with a larger buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if any key or value cannot be read or is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    pub fn metadata(&self) -> Result<Vec<(String, String)>, StringFromModelError> {
        let count = self.meta_count();
        let mut result = Vec::with_capacity(count as usize);
        for i in 0..count {
            let key = self.meta_key_by_index(i, 256)?;
            let val = self.meta_val_str_by_index(i, 4096)?;
            result.push((key, val));
        }
        Ok(result)
    }

    /// Check if the model has an encoder.
    #[must_use]
    pub fn has_encoder(&self) -> bool {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_has_encoder(self.model.as_ptr()) }
    }

    /// Check if the model has a decoder.
    #[must_use]
    pub fn has_decoder(&self) -> bool {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_has_decoder(self.model.as_ptr()) }
    }

    /// Check if the model is recurrent (e.g. Mamba, RWKV).
    #[must_use]
    pub fn is_recurrent(&self) -> bool {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_is_recurrent(self.model.as_ptr()) }
    }

    /// Check if the model is a hybrid model.
    #[must_use]
    pub fn is_hybrid(&self) -> bool {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_is_hybrid(self.model.as_ptr()) }
    }

    /// Check if the model is a diffusion model.
    #[must_use]
    pub fn is_diffusion(&self) -> bool {
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe { llama_model_is_diffusion(self.model.as_ptr()) }
    }

    /// Get chat template from model.
    ///
    /// # Errors
    ///
    /// - If the model does not have a chat template, it will return an error.
    /// - If the chat template is not a valid `CString`, it will return an error.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let chat_template = model.get_chat_template(1024)?;
    /// # Ok(())
    /// # }
    /// ```
    #[deprecated(
        since = "0.7.0",
        note = "use `chat_template(None)`, which borrows llama.cpp's own pointer \
                instead of copying into a caller-sized buffer, and can reach named \
                variants such as `chat_template(Some(\"tool_use\"))`"
    )]
    #[allow(clippy::missing_panics_doc)] // We statically know this will not panic as long as the buffer size is sufficient
    pub fn get_chat_template(&self, buf_size: usize) -> Result<String, ChatTemplateError> {
        // longest known template is about 1200 bytes from llama.cpp
        let chat_temp = CString::new(vec![b'*'; buf_size]).expect("no null");
        let chat_ptr = chat_temp.into_raw();
        let chat_name = CString::new("tokenizer.chat_template").expect("no null bytes");

        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let ret = unsafe {
            llama_model_meta_val_str(self.model.as_ptr(), chat_name.as_ptr(), chat_ptr, buf_size)
        };

        if ret < 0 {
            return Err(ChatTemplateError::MissingTemplate(ret));
        }

        // SAFETY: the bytes come from llama.cpp's own output and contain no interior NUL,
        // which is what the unchecked constructor requires.
        let template_c = unsafe { CString::from_raw(chat_ptr) };
        let template = template_c.to_str()?;

        let ret: usize = ret.try_into().unwrap();
        if template.len() < ret {
            return Err(ChatTemplateError::BuffSizeError(ret + 1));
        }

        Ok(template.to_owned())
    }

    /// Loads a model from a file.
    ///
    /// This function loads a model from a specified file path and returns the corresponding `LlamaModel` instance.
    ///
    /// # Errors
    ///
    /// - If the path cannot be converted to a string or if the model file does not exist, it will return an error.
    /// - If the model cannot be loaded (e.g., due to an invalid or corrupted model file), it will return a `LlamaModelLoadError`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// # Ok(())
    /// # }
    /// ```
    #[tracing::instrument(skip_all, fields(params))]
    pub fn load_from_file(
        _: &LlamaBackend,
        path: impl AsRef<Path>,
        params: &LlamaModelParams,
    ) -> Result<Self, LlamaModelLoadError> {
        let path = path.as_ref();
        debug_assert!(
            Path::new(path).exists(),
            "{} does not exist",
            path.display()
        );
        let path = path
            .to_str()
            .ok_or(LlamaModelLoadError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let llama_model = unsafe { llama_model_load_from_file(cstr.as_ptr(), params.params) };

        let model = NonNull::new(llama_model).ok_or(LlamaModelLoadError::NullResult)?;

        tracing::debug!(?path, "Loaded model");
        Ok(LlamaModel { model })
    }

    /// Load a model from multiple split files.
    ///
    /// This function loads a model that has been split across multiple files. This is useful for
    /// very large models that exceed filesystem limitations or need to be distributed across
    /// multiple storage devices.
    ///
    /// # Arguments
    ///
    /// * `paths` - A slice of paths to the split model files
    /// * `params` - The model parameters
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Any of the paths cannot be converted to a C string
    /// - The model fails to load from the splits
    /// - Any path doesn't exist or isn't accessible
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::{LlamaModel, params::LlamaModelParams};
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let params = LlamaModelParams::default();
    ///
    /// let paths = vec![
    ///     "model-00001-of-00003.gguf",
    ///     "model-00002-of-00003.gguf",
    ///     "model-00003-of-00003.gguf",
    /// ];
    ///
    /// let model = LlamaModel::load_from_splits(&backend, &paths, &params)?;
    /// # Ok(())
    /// # }
    /// ```
    #[tracing::instrument(skip_all)]
    pub fn load_from_splits(
        _: &LlamaBackend,
        paths: &[impl AsRef<Path>],
        params: &LlamaModelParams,
    ) -> Result<Self, LlamaModelLoadError> {
        // Convert paths to C strings
        let c_strings: Vec<CString> = paths
            .iter()
            .map(|p| {
                let path = p.as_ref();
                debug_assert!(path.exists(), "{} does not exist", path.display());
                let path_str = path
                    .to_str()
                    .ok_or(LlamaModelLoadError::PathToStrError(path.to_path_buf()))?;
                CString::new(path_str).map_err(LlamaModelLoadError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Create array of pointers to C strings
        let c_ptrs: Vec<*const c_char> = c_strings.iter().map(|s| s.as_ptr()).collect();

        // Load the model from splits
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        let llama_model = unsafe {
            llama_model_load_from_splits(c_ptrs.as_ptr().cast_mut(), c_ptrs.len(), params.params)
        };

        let model = NonNull::new(llama_model).ok_or(LlamaModelLoadError::NullResult)?;

        tracing::debug!("Loaded model from {} splits", paths.len());
        Ok(LlamaModel { model })
    }

    /// Load a model from a `FILE` pointer.
    ///
    /// # Safety
    ///
    /// The `file` pointer must be a valid, open `FILE*`.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be loaded.
    pub unsafe fn load_from_file_ptr(
        file: *mut llama_cpp_sys_4::FILE,
        params: &LlamaModelParams,
    ) -> Result<Self, LlamaModelLoadError> {
        let model = llama_cpp_sys_4::llama_model_load_from_file_ptr(file, params.params);
        let model = NonNull::new(model).ok_or(LlamaModelLoadError::NullResult)?;
        Ok(LlamaModel { model })
    }

    /// Initialize a model from user-provided data.
    ///
    /// # Safety
    ///
    /// The metadata, callback, and user data must be valid.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be initialized.
    pub unsafe fn init_from_user(
        metadata: *mut llama_cpp_sys_4::gguf_context,
        set_tensor_data: llama_cpp_sys_4::llama_model_set_tensor_data_t,
        set_tensor_data_ud: *mut std::ffi::c_void,
        params: &LlamaModelParams,
    ) -> Result<Self, LlamaModelLoadError> {
        let model = llama_cpp_sys_4::llama_model_init_from_user(
            metadata,
            set_tensor_data,
            set_tensor_data_ud,
            params.params,
        );
        let model = NonNull::new(model).ok_or(LlamaModelLoadError::NullResult)?;
        Ok(LlamaModel { model })
    }

    /// Save the model to a file.
    ///
    /// # Panics
    ///
    /// Panics if the path contains null bytes.
    pub fn save_to_file(&self, path: impl AsRef<Path>) {
        let path = path.as_ref();
        let path_str = path.to_str().expect("path is not valid UTF-8");
        let c_path = CString::new(path_str).expect("path contains null bytes");
        // SAFETY: `self.model` is non-null and kept alive by this borrow, and the remaining arguments are
        // scalars llama.cpp validates itself.
        unsafe {
            llama_model_save_to_file(self.model.as_ptr(), c_path.as_ptr());
        }
    }

    /// Get the list of built-in chat templates.
    ///
    /// Returns the names of all chat templates that are built into llama.cpp.
    ///
    /// # Panics
    ///
    /// Panics if any template name is not valid UTF-8.
    #[allow(clippy::cast_sign_loss)]
    #[must_use]
    pub fn chat_builtin_templates() -> Vec<String> {
        // First call to get count
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let count = unsafe { llama_chat_builtin_templates(std::ptr::null_mut(), 0) };
        if count <= 0 {
            return Vec::new();
        }
        let count = count as usize;
        let mut ptrs: Vec<*const c_char> = vec![std::ptr::null(); count];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        unsafe {
            llama_chat_builtin_templates(ptrs.as_mut_ptr(), count);
        }
        ptrs.iter()
            .map(|&p| {
                // SAFETY: the pointer comes from llama.cpp and points at a NUL-terminated string
                // it owns, which outlives the borrow taken here.
                let cstr = unsafe { CStr::from_ptr(p) };
                cstr.to_str()
                    .expect("template name is not valid UTF-8")
                    .to_owned()
            })
            .collect()
    }

    /// Initializes a lora adapter from a file.
    ///
    /// This function initializes a Lora adapter, which is a model extension used to adapt or fine-tune the existing model
    /// to a specific domain or task. The adapter file is typically in the form of a binary or serialized file that can be applied
    /// to the model for improved performance on specialized tasks.
    ///
    /// # Errors
    ///
    /// - If the adapter file path cannot be converted to a string or if the adapter cannot be initialized, it will return an error.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let adapter = model.lora_adapter_init("path/to/lora/adapter")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn lora_adapter_init(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<LlamaLoraAdapter, LlamaLoraAdapterInitError> {
        let path = path.as_ref();
        debug_assert!(
            Path::new(path).exists(),
            "{} does not exist",
            path.display()
        );

        let path = path
            .to_str()
            .ok_or(LlamaLoraAdapterInitError::PathToStrError(
                path.to_path_buf(),
            ))?;

        let cstr = CString::new(path)?;
        // SAFETY: the adapter handle and the model it came from are both alive for the
        // call; any path argument is a `CString` that outlives it.
        let adapter = unsafe { llama_adapter_lora_init(self.model.as_ptr(), cstr.as_ptr()) };

        let adapter = NonNull::new(adapter).ok_or(LlamaLoraAdapterInitError::NullResult)?;

        tracing::debug!(?path, "Initialized lora adapter");
        Ok(LlamaLoraAdapter {
            lora_adapter: adapter,
        })
    }

    /// Initialize a `LoRA` adapter from an open `FILE` pointer, reading from its
    /// current position.
    ///
    /// Wraps `llama_adapter_lora_init_from_file_ptr`
    /// ([llama.cpp #28993](https://github.com/ggml-org/llama.cpp/pull/28993)),
    /// the counterpart to
    /// [`LlamaModel::load_from_file_ptr`]. Use it when the adapter GGUF is
    /// *embedded* in a larger file — appended to an executable, or packed into
    /// an archive — which is the one thing
    /// [`Self::lora_adapter_init`] cannot do, since it opens the path itself
    /// and reads from byte zero. For an adapter that is its own file, use that
    /// instead.
    ///
    /// The adapter does not keep the `FILE`: llama.cpp reads what it needs
    /// before returning, exactly as `llama_adapter_lora_init` does before it
    /// `fclose`s its own handle. So the caller still owns the handle and should
    /// close it, and the returned [`LlamaLoraAdapter`] stays valid afterwards.
    ///
    /// # Safety
    ///
    /// `file` must be a valid, open `FILE*` positioned at the start of the
    /// adapter GGUF. Reading advances the position and llama.cpp does not
    /// restore it.
    ///
    /// # Errors
    ///
    /// Returns [`LlamaLoraAdapterInitError::NullResult`] if `file` is null or
    /// llama.cpp could not read an adapter from it; the reason is in the
    /// llama.cpp log.
    pub unsafe fn lora_adapter_init_from_file_ptr(
        &self,
        file: *mut llama_cpp_sys_4::FILE,
    ) -> Result<LlamaLoraAdapter, LlamaLoraAdapterInitError> {
        let adapter =
            llama_cpp_sys_4::llama_adapter_lora_init_from_file_ptr(self.model.as_ptr(), file);
        let adapter = NonNull::new(adapter).ok_or(LlamaLoraAdapterInitError::NullResult)?;

        tracing::debug!("Initialized lora adapter from a FILE pointer");
        Ok(LlamaLoraAdapter {
            lora_adapter: adapter,
        })
    }

    /// Initialize a `LoRA` adapter from an adapter GGUF embedded at `offset`
    /// inside a larger file.
    ///
    /// [`Self::lora_adapter_init`] opens the path itself and reads from byte
    /// zero, so it only works for an adapter that is its own file. This is the
    /// safe way to reach llama.cpp's `FILE *`-based loader for the other case:
    /// an adapter appended to an executable, packed into an archive, or stored
    /// alongside other blobs. Pass `0` and it behaves like
    /// [`Self::lora_adapter_init`].
    ///
    /// The handle is opened, positioned, read and closed inside this call;
    /// llama.cpp does not keep it.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use llama_cpp_4::model::LlamaModel;
    /// # fn f(model: &LlamaModel) -> Result<(), Box<dyn std::error::Error>> {
    /// // The adapter starts 4 KiB into a bundle of several.
    /// let adapter = model.lora_adapter_init_at_offset("bundle.bin", 4096)?;
    /// # drop(adapter);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// - [`LlamaLoraAdapterInitError::FileOpen`] if the file cannot be opened.
    /// - [`LlamaLoraAdapterInitError::FileSeek`] if it cannot be positioned at
    ///   `offset` — including an `offset` too large for a 32-bit target's file
    ///   offsets.
    /// - [`LlamaLoraAdapterInitError::NullResult`] if llama.cpp could not read
    ///   an adapter from that position; the reason is in the llama.cpp log.
    pub fn lora_adapter_init_at_offset(
        &self,
        path: impl AsRef<Path>,
        offset: u64,
    ) -> Result<LlamaLoraAdapter, LlamaLoraAdapterInitError> {
        let path = path.as_ref();

        let mut file = crate::cfile::CFile::open_read(path).map_err(|e| {
            LlamaLoraAdapterInitError::FileOpen {
                path: path.to_path_buf(),
                reason: e.to_string(),
            }
        })?;
        file.seek_to(offset)
            .map_err(|e| LlamaLoraAdapterInitError::FileSeek {
                path: path.to_path_buf(),
                offset,
                reason: e.to_string(),
            })?;

        // SAFETY: `file` is open for the duration of the call, and llama.cpp
        // does not retain it — it reads what it needs before returning, just as
        // `llama_adapter_lora_init` does before closing its own handle.
        let adapter = unsafe { self.lora_adapter_init_from_file_ptr(file.as_ptr()) }?;

        tracing::debug!(?path, offset, "Initialized lora adapter at offset");
        Ok(adapter)
    }

    /// Create a new context from this model.
    ///
    /// This function creates a new context for the model, which is used to manage and perform computations for inference,
    /// including token generation, embeddings, and other tasks that the model can perform. The context allows fine-grained
    /// control over model parameters for a specific task.
    ///
    /// # Errors
    ///
    /// - There are various potential failures such as invalid parameters or a failure to allocate the context. See [`LlamaContextLoadError`]
    ///   for more detailed error descriptions.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::LlamaModel;
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::context::params::LlamaContextParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let context = model.new_context(&backend, LlamaContextParams::default())?;
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_context(
        &self,
        _: &LlamaBackend,
        mut params: LlamaContextParams,
    ) -> Result<LlamaContext<'_>, LlamaContextLoadError> {
        // Apply TurboQuant attn-rotation preference before the KV cache is
        // initialised inside llama_init_from_model.
        let prev_rot_var = std::env::var("LLAMA_ATTN_ROT_DISABLE").ok();
        if params.attn_rot_disabled {
            // SAFETY: we restore the value right after the call.
            #[allow(unused_unsafe)]
            unsafe {
                std::env::set_var("LLAMA_ATTN_ROT_DISABLE", "1");
            }
        } else if std::env::var("LLAMA_ATTN_ROT_DISABLE").is_ok() {
            // params say "enabled" – only clear if it was previously unset
            // (respect explicit user env var).
        }

        let context_type = params.ctx_type();
        let context_params = params.context_params;
        let embeddings_enabled = params.embeddings();
        // SAFETY: the model outlives the context by the lifetime on the return type, and
        // the params are a plain struct passed by value. The result is checked
        // for null before being wrapped.
        let context = unsafe { llama_init_from_model(self.model.as_ptr(), context_params) };

        // Restore the env-var to its previous state.
        #[allow(unused_unsafe)]
        match prev_rot_var {
            // SAFETY: setting an environment variable races with any concurrent `getenv` in
            // the process. This runs during model setup, before any thread that
            // could read it is started, which is the only point it is safe to do.
            Some(v) => unsafe { std::env::set_var("LLAMA_ATTN_ROT_DISABLE", v) },
            // SAFETY: setting an environment variable races with any concurrent `getenv` in
            // the process. This runs during model setup, before any thread that
            // could read it is started, which is the only point it is safe to do.
            None if params.attn_rot_disabled => unsafe {
                std::env::remove_var("LLAMA_ATTN_ROT_DISABLE");
            },
            None => {}
        }

        let context = NonNull::new(context).ok_or(LlamaContextLoadError::NullReturn)?;
        let tensor_transactions = params.tensor_transactions.take();
        Ok(LlamaContext::new(
            self,
            context,
            embeddings_enabled,
            context_type,
            tensor_transactions,
        ))
    }

    /// Apply the model's chat template to a sequence of messages.
    ///
    /// This function applies the model's chat template to the provided chat messages, formatting them accordingly. The chat
    /// template determines the structure or style of conversation between the system and user, such as token formatting,
    /// role separation, and more. The template can be customized by providing an optional template string, or if `None`
    /// is provided, the default template used by `llama.cpp` will be applied.
    ///
    /// For more information on supported templates, visit:
    /// <https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template>
    ///
    /// # Arguments
    ///
    /// - `tmpl`: An optional custom template string. If `None`, the default template will be used.
    /// - `chat`: A vector of `LlamaChatMessage` instances, which represent the conversation between the system and user.
    /// - `add_ass`: A boolean flag indicating whether additional system-specific instructions (like "assistant") should be included.
    ///
    /// # Errors
    ///
    /// There are several possible points of failure when applying the chat template:
    /// - Insufficient buffer size to hold the formatted chat (this will return `ApplyChatTemplateError::BuffSizeError`).
    /// - If the template or messages cannot be processed properly, various errors from `ApplyChatTemplateError` may occur.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use llama_cpp_4::model::{LlamaModel, LlamaChatMessage};
    /// use llama_cpp_4::model::params::LlamaModelParams;
    /// use llama_cpp_4::llama_backend::LlamaBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let backend = LlamaBackend::init()?;
    /// let model = LlamaModel::load_from_file(&backend, "path/to/model", &LlamaModelParams::default())?;
    /// let chat = vec![
    ///     LlamaChatMessage::new("user".to_string(), "Hello!".to_string())?,
    ///     LlamaChatMessage::new("assistant".to_string(), "Hi! How can I assist you today?".to_string())?,
    /// ];
    /// let formatted_chat = model.apply_chat_template(None, &chat, true)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Notes
    ///
    /// The provided buffer is twice the length of the messages by default, which is recommended by the `llama.cpp` documentation.
    /// # Panics
    ///
    /// Panics if the buffer length exceeds `i32::MAX`.
    #[tracing::instrument(skip_all)]
    pub fn apply_chat_template(
        &self,
        tmpl: Option<&str>,
        chat: &[LlamaChatMessage],
        add_ass: bool,
    ) -> Result<String, ApplyChatTemplateError> {
        // Compute raw message byte total from the original LlamaChatMessage vec
        // *before* we shadow `chat` with the sys-type vec below.
        let message_length = chat.iter().fold(0usize, |acc, c| {
            acc + c.role.to_bytes().len() + c.content.to_bytes().len()
        });

        // Build our llama_cpp_sys chat messages (raw pointers into CStrings).
        let chat_sys: Vec<llama_chat_message> = chat
            .iter()
            .map(|c| llama_chat_message {
                role: c.role.as_ptr(),
                content: c.content.as_ptr(),
            })
            .collect();

        // Set the tmpl pointer.
        let tmpl_cstring = tmpl.map(CString::new).transpose()?;
        let tmpl_ptr = tmpl_cstring
            .as_ref()
            .map_or(std::ptr::null(), |s| s.as_ptr());

        // `message_length * 4` is far too small for models whose built-in chat
        // template adds a long default system prompt (e.g. Qwen3.5 prepends
        // ~80+ chars of markup even for a one-word user message).  Start with
        // at least 4 KiB so short inputs like "hi" always have room.
        //
        // `llama_chat_apply_template` returns the number of bytes it *actually*
        // needed when the buffer was too small, so we retry exactly once with
        // that precise size rather than giving up immediately.
        let mut buf_size = message_length.saturating_mul(4).max(4096);

        for _ in 0..2 {
            // Use u8 so that as_mut_ptr()/as_ptr() match the binding (*mut u8 / *const u8).
            let mut buff = vec![0u8; buf_size];
            // SAFETY: the template and message pointers are alive for the
            // call, and `buff`'s pointer and length are passed together so
            // llama.cpp cannot write past it. A return larger than the
            // buffer means nothing was written and the loop retries with
            // exactly the size it reported.
            let res = unsafe {
                llama_chat_apply_template(
                    tmpl_ptr,
                    chat_sys.as_ptr(),
                    chat_sys.len(),
                    add_ass,
                    buff.as_mut_ptr().cast(),
                    i32::try_from(buff.len()).expect("buffer length fits in i32"),
                )
            };

            if res < 0 {
                return Err(ApplyChatTemplateError::BuffSizeError);
            }

            #[allow(clippy::cast_sign_loss)]
            let needed = res as usize;
            if needed > buf_size {
                // Buffer was too small — retry with the exact size llama.cpp reported.
                buf_size = needed + 1; // +1 for null terminator
                continue;
            }

            // SAFETY: llama_chat_apply_template wrote a NUL-terminated string
            // into `buff`; `needed` bytes were used.
            let formatted = unsafe {
                CStr::from_ptr(buff.as_ptr().cast())
                    .to_string_lossy()
                    .into_owned()
            };
            return Ok(formatted);
        }

        Err(ApplyChatTemplateError::BuffSizeError)
    }

    /// Build a split GGUF file path for a specific chunk.
    ///
    /// This utility function creates the standardized filename for a split model chunk
    /// following the pattern: `{prefix}-{split_no:05d}-of-{split_count:05d}.gguf`
    ///
    /// # Arguments
    ///
    /// * `path_prefix` - The base path and filename prefix
    /// * `split_no` - The split number (1-indexed)
    /// * `split_count` - The total number of splits
    ///
    /// # Returns
    ///
    /// Returns the formatted split path as a String
    ///
    /// # Example
    ///
    /// ```
    /// use llama_cpp_4::model::LlamaModel;
    ///
    /// let path = LlamaModel::split_path("/models/llama", 1, 4);
    /// assert_eq!(path, "/models/llama-00002-of-00004.gguf");
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the path prefix contains a null byte.
    #[must_use]
    pub fn split_path(path_prefix: &str, split_no: i32, split_count: i32) -> String {
        let mut buffer = vec![0u8; 1024];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let len = unsafe {
            llama_split_path(
                buffer.as_mut_ptr().cast::<c_char>(),
                buffer.len(),
                CString::new(path_prefix).unwrap().as_ptr(),
                split_no,
                split_count,
            )
        };

        let len = usize::try_from(len).expect("split_path length fits in usize");
        buffer.truncate(len);
        String::from_utf8(buffer).unwrap_or_default()
    }

    /// Extract the path prefix from a split filename.
    ///
    /// This function extracts the base path prefix from a split model filename,
    /// but only if the `split_no` and `split_count` match the pattern in the filename.
    ///
    /// # Arguments
    ///
    /// * `split_path` - The full path to the split file
    /// * `split_no` - The expected split number
    /// * `split_count` - The expected total number of splits
    ///
    /// # Returns
    ///
    /// Returns the path prefix if the pattern matches, or None if it doesn't
    ///
    /// # Example
    ///
    /// ```
    /// use llama_cpp_4::model::LlamaModel;
    ///
    /// let prefix = LlamaModel::split_prefix("/models/llama-00002-of-00004.gguf", 1, 4);
    /// assert_eq!(prefix, Some("/models/llama".to_string()));
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the split path contains a null byte.
    #[must_use]
    pub fn split_prefix(split_path: &str, split_no: i32, split_count: i32) -> Option<String> {
        let mut buffer = vec![0u8; 1024];
        // SAFETY: the buffer's pointer and capacity are passed together, so llama.cpp
        // cannot write past it; a negative return means the buffer was too small
        // and nothing was written. Any string arguments are `CString`s alive for
        // the call.
        let len = unsafe {
            llama_split_prefix(
                buffer.as_mut_ptr().cast::<c_char>(),
                buffer.len(),
                CString::new(split_path).unwrap().as_ptr(),
                split_no,
                split_count,
            )
        };

        if len > 0 {
            let len = usize::try_from(len).expect("split_prefix length fits in usize");
            buffer.truncate(len);
            String::from_utf8(buffer).ok()
        } else {
            None
        }
    }
}

#[allow(clippy::cast_precision_loss)]
impl fmt::Display for LlamaModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let desc = self.desc(256).unwrap_or_else(|_| "unknown".to_string());
        write!(
            f,
            "{desc} | {layers}L {heads}H {embd}E | {params} params | {size:.1} MiB",
            layers = self.n_layer(),
            heads = self.n_head(),
            embd = self.n_embd(),
            params = self.n_params(),
            size = self.model_size() as f64 / (1024.0 * 1024.0),
        )
    }
}

impl Drop for LlamaModel {
    fn drop(&mut self) {
        // SAFETY: this runs once from `Drop` on a non-null handle, and nothing reads it
        // afterwards.
        unsafe { llama_model_free(self.model.as_ptr()) }
    }
}

/// Defines the possible types of vocabulary used by the model.
///
/// The model may use different types of vocabulary depending on the tokenization method chosen during training.
/// This enum represents these types, specifically `BPE` (Byte Pair Encoding) and `SPM` (`SentencePiece`).
///
/// # Variants
///
/// - `BPE`: Byte Pair Encoding, a common tokenization method used in NLP tasks.
/// - `SPM`: `SentencePiece`, another popular tokenization method for NLP models.
///
/// # Example
///
/// ```no_run
/// use llama_cpp_4::model::VocabType;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let vocab_type = VocabType::BPE;
/// match vocab_type {
///     VocabType::BPE => println!("The model uses Byte Pair Encoding (BPE)"),
///     VocabType::SPM => println!("The model uses SentencePiece (SPM)"),
/// }
/// # Ok(())
/// # }
/// ```
#[repr(u32)]
#[derive(Debug, Eq, Copy, Clone, PartialEq)]
pub enum VocabType {
    /// Byte Pair Encoding
    BPE = LLAMA_VOCAB_TYPE_BPE as _,
    /// Sentence Piece Tokenizer
    SPM = LLAMA_VOCAB_TYPE_SPM as _,
}

/// Error that occurs when trying to convert a `llama_vocab_type` to a `VocabType`.
///
/// This error is raised when the integer value returned by the system does not correspond to a known vocabulary type.
///
/// # Variants
///
/// - `UnknownValue`: The error is raised when the value is not a valid `llama_vocab_type`. The invalid value is returned with the error.
///
/// # Example
///
/// ```no_run
/// use llama_cpp_4::model::LlamaTokenTypeFromIntError;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let invalid_value = 999; // Not a valid vocabulary type
/// let error = LlamaTokenTypeFromIntError::UnknownValue(invalid_value);
/// println!("Error: {}", error);
/// # Ok(())
/// # }
/// ```
#[derive(thiserror::Error, Debug, Eq, PartialEq)]
pub enum LlamaTokenTypeFromIntError {
    /// The value is not a valid `llama_token_type`. Contains the int value that was invalid.
    #[error("Unknown Value {0}")]
    UnknownValue(llama_vocab_type),
}

impl TryFrom<llama_vocab_type> for VocabType {
    type Error = LlamaTokenTypeFromIntError;

    fn try_from(value: llama_vocab_type) -> Result<Self, Self::Error> {
        match value {
            LLAMA_VOCAB_TYPE_BPE => Ok(VocabType::BPE),
            LLAMA_VOCAB_TYPE_SPM => Ok(VocabType::SPM),
            unknown => Err(LlamaTokenTypeFromIntError::UnknownValue(unknown)),
        }
    }
}
