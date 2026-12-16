//! Owns TensorFlow Lite interpreters and copies float tensors through the C API.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use libloading::Library;

const TFLITE_OK: c_int = 0;
const TFLITE_FLOAT32: c_int = 1;

// Keep the exported C symbol names and signatures together.
macro_rules! declare_c_api {
    ($($(#[$attribute:meta])* fn $name:ident($($param:ident: $argument:ty),*) $(-> $result:ty)?;)+) => {
        #[cfg(feature = "bundled-runtime")]
        unsafe extern "C" {
            $($(#[$attribute])* fn $name($($param: $argument),*) $(-> $result)?;)+
        }

        #[allow(non_snake_case)]
        struct Api {
            $($(#[$attribute])* $name: unsafe extern "C" fn($($argument),*) $(-> $result)?,)+
            _library: Option<Library>,
        }

        impl Api {
            /// Loads the C functions before storing the handle that keeps them alive.
            #[allow(non_snake_case)]
            unsafe fn new(path: &Path) -> Result<Self, String> {
                let resolved = path.canonicalize()
                    .map_err(|error| format!("loading TFLite from {}: {error}", path.display()))?;
                let library = unsafe { Library::new(resolved) }
                    .map_err(|error| format!("loading TFLite from {}: {error}", path.display()))?;
                $(
                    $(#[$attribute])*
                    let $name = *unsafe {
                        library.get::<unsafe extern "C" fn($($argument),*) $(-> $result)?>(stringify!($name).as_bytes())
                    }.map_err(|error| format!("loading {}: {error}", stringify!($name)))?;
                )+
                Ok(Self { $($(#[$attribute])* $name,)+ _library: Some(library) })
            }

            #[cfg(feature = "bundled-runtime")]
            fn linked() -> Self {
                Self { $($(#[$attribute])* $name,)+ _library: None }
            }
        }
    };
}

declare_c_api! {
    fn TfLiteVersion() -> *const c_char;
    fn TfLiteModelCreate(model_data: *const c_void, model_size: usize) -> *mut c_void;
    fn TfLiteModelCreateFromFile(path: *const c_char) -> *mut c_void;
    fn TfLiteModelDelete(model: *mut c_void);
    fn TfLiteInterpreterOptionsCreate() -> *mut c_void;
    fn TfLiteInterpreterOptionsDelete(options: *mut c_void);
    fn TfLiteInterpreterOptionsSetNumThreads(options: *mut c_void, threads: i32);
    fn TfLiteInterpreterOptionsAddDelegate(options: *mut c_void, delegate: *mut c_void);
    fn TfLiteInterpreterCreate(model: *const c_void, options: *const c_void) -> *mut c_void;
    fn TfLiteInterpreterDelete(interpreter: *mut c_void);
    fn TfLiteInterpreterAllocateTensors(interpreter: *mut c_void) -> c_int;
    fn TfLiteInterpreterGetInputTensorCount(interpreter: *const c_void) -> i32;
    fn TfLiteInterpreterGetOutputTensorCount(interpreter: *const c_void) -> i32;
    fn TfLiteInterpreterGetInputTensor(interpreter: *mut c_void, index: i32) -> *mut c_void;
    fn TfLiteInterpreterGetOutputTensor(interpreter: *const c_void, index: i32) -> *const c_void;
    fn TfLiteTensorType(tensor: *const c_void) -> c_int;
    fn TfLiteTensorByteSize(tensor: *const c_void) -> usize;
    fn TfLiteTensorCopyFromBuffer(tensor: *mut c_void, bytes: *const c_void, len: usize) -> c_int;
    fn TfLiteTensorCopyToBuffer(tensor: *const c_void, bytes: *mut c_void, len: usize) -> c_int;
    fn TfLiteInterpreterInvoke(interpreter: *mut c_void) -> c_int;
    fn TfLiteXNNPackDelegateDelete(delegate: *mut c_void);
    fn nui_tflite_create_xnnpack(threads: i32) -> *mut c_void;
    fn nui_tflite_register_attention_ops(options: *mut c_void);
    fn nui_tflite_source_commit() -> *const c_char;
    fn nui_tflite_source_dirty() -> c_int;
    fn nui_tflite_built_by_core_build_rs() -> c_int;
}

/// Source and version reported by the inference runtime resolved in this process.
pub struct Provenance {
    pub tflite_version: String,
    pub source_commit: String,
    pub source_dirty: Option<bool>,
    pub built_by_core_build_rs: bool,
}

/// Shares the loaded or linked TensorFlow Lite runtime among model interpreters.
#[derive(Clone)]
pub struct Runtime(Arc<Api>);

impl Runtime {
    /// Uses the TensorFlow Lite shared library the application links against at build time.
    #[cfg(feature = "bundled-runtime")]
    pub fn linked() -> Self {
        Self(Arc::new(Api::linked()))
    }

    /// Loads the repository's TFLite C library and its delegate and registration helpers.
    ///
    /// # Safety
    /// The library must come from a trusted build and implement the C ABI declared in this module.
    pub unsafe fn load(path: &Path) -> Result<Self, String> {
        Ok(Self(Arc::new(unsafe { Api::new(path)? })))
    }

    /// Copies build provenance from the TensorFlow Lite runtime that executes model inference.
    pub fn provenance(&self) -> Provenance {
        let api = &self.0;
        // Both accessors return static C strings owned by the loaded library.
        unsafe {
            Provenance {
                tflite_version: copy_c_string((api.TfLiteVersion)()),
                source_commit: copy_c_string((api.nui_tflite_source_commit)()),
                source_dirty: match (api.nui_tflite_source_dirty)() {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                },
                built_by_core_build_rs: (api.nui_tflite_built_by_core_build_rs)() == 1,
            }
        }
    }

    /// Opens a fixed-shape float32 model with the configured XNNPACK delegate.
    pub fn open(
        &self,
        path: &Path,
        xnnpack_threads: i32,
        attention: bool,
    ) -> Result<Model, String> {
        let path = CString::new(path.as_os_str().as_bytes())
            .map_err(|error| format!("invalid model path: {error}"))?;
        let handle = unsafe { (self.0.TfLiteModelCreateFromFile)(path.as_ptr()) };
        if handle.is_null() {
            return Err(format!("opening TFLite model {:?} failed", path));
        }
        self.configure_model(handle, None, xnnpack_threads, attention)
    }

    /// Opens an in-memory FlatBuffer and keeps its allocation alive for the interpreter.
    pub(crate) fn open_bytes(&self, bytes: Vec<u8>, xnnpack_threads: i32) -> Result<Model, String> {
        let handle = unsafe { (self.0.TfLiteModelCreate)(bytes.as_ptr().cast(), bytes.len()) };
        if handle.is_null() {
            return Err("opening in-memory TFLite model failed".to_owned());
        }
        self.configure_model(handle, Some(bytes), xnnpack_threads, false)
    }

    /// Attaches the delegate and allocates tensors for a newly opened model.
    fn configure_model(
        &self,
        handle: *mut c_void,
        bytes: Option<Vec<u8>>,
        xnnpack_threads: i32,
        attention: bool,
    ) -> Result<Model, String> {
        let api = &self.0;
        // Each handle is recorded immediately so early returns drop initialized resources.
        let mut model = Model {
            api: Arc::clone(api),
            model: handle,
            delegate: ptr::null_mut(),
            interpreter: ptr::null_mut(),
            _bytes: bytes,
        };
        unsafe {
            model.delegate = (api.nui_tflite_create_xnnpack)(xnnpack_threads);
            if model.delegate.is_null() {
                return Err("creating the XNNPACK delegate failed".to_owned());
            }
            let options = (api.TfLiteInterpreterOptionsCreate)();
            if options.is_null() {
                return Err("creating TFLite interpreter options failed".to_owned());
            }
            (api.TfLiteInterpreterOptionsSetNumThreads)(options, 1);
            if attention {
                (api.nui_tflite_register_attention_ops)(options);
            }
            (api.TfLiteInterpreterOptionsAddDelegate)(options, model.delegate);
            model.interpreter = (api.TfLiteInterpreterCreate)(model.model, options);
            (api.TfLiteInterpreterOptionsDelete)(options);
            if model.interpreter.is_null() {
                return Err("creating the TFLite interpreter failed".to_owned());
            }
            check(
                (api.TfLiteInterpreterAllocateTensors)(model.interpreter),
                "allocating tensors",
            )?;
            if (api.TfLiteInterpreterGetInputTensorCount)(model.interpreter) != 1 {
                return Err("expected one TFLite input tensor".to_owned());
            }
        }
        Ok(model)
    }
}

/// Returns the build's `tracking_bundle/` directory, where the trackers look for
/// model files under `mediapipe/modules/`.
#[cfg(feature = "bundled-runtime")]
pub fn bundled_model_root() -> &'static Path {
    Path::new(env!("NUI_MEDIAPIPE_MODEL_ROOT"))
}

/// Owns one interpreter and the model and delegate it references.
pub struct Model {
    api: Arc<Api>,
    model: *mut c_void,
    delegate: *mut c_void,
    interpreter: *mut c_void,
    _bytes: Option<Vec<u8>>,
}

// The pinned CPU interpreter and XNNPACK delegate can move between threads. A Model owns
// all three handles, and invocation requires exclusive access to the interpreter.
unsafe impl Send for Model {}

impl Model {
    /// Checks the allocated model's float32 tensor lengths without running inference.
    pub(crate) fn validate_io_lengths(&self, input_len: usize, output_lengths: &[usize]) -> Result<(), String> {
        let api = &self.api;
        unsafe {
            let input = (api.TfLiteInterpreterGetInputTensor)(self.interpreter, 0);
            if float_tensor_bytes(api, input)? / size_of::<f32>() != input_len {
                return Err(format!("expected a TFLite input tensor with {input_len} floats"));
            }
            if (api.TfLiteInterpreterGetOutputTensorCount)(self.interpreter) as usize != output_lengths.len() {
                return Err(format!("expected {} TFLite output tensors", output_lengths.len()));
            }
            for (index, &length) in output_lengths.iter().enumerate() {
                let output = (api.TfLiteInterpreterGetOutputTensor)(self.interpreter, index as i32);
                if float_tensor_bytes(api, output)? / size_of::<f32>() != length {
                    return Err(format!("expected TFLite output tensor {index} to contain {length} floats"));
                }
            }
        }
        Ok(())
    }

    /// Runs the interpreter on one flattened input tensor and copies the outputs in model order.
    pub fn invoke(&mut self, input: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        let api = &self.api;
        // The interpreter owns the tensor handles. They are consumed before another invocation.
        unsafe {
            let tensor = (api.TfLiteInterpreterGetInputTensor)(self.interpreter, 0);
            let bytes = float_tensor_bytes(api, tensor)?;
            if bytes != std::mem::size_of_val(input) {
                return Err(format!(
                    "expected {} input floats, received {}",
                    bytes / size_of::<f32>(),
                    input.len()
                ));
            }
            check(
                (api.TfLiteTensorCopyFromBuffer)(tensor, input.as_ptr().cast(), bytes),
                "copying input",
            )?;
            check(
                (api.TfLiteInterpreterInvoke)(self.interpreter),
                "running inference",
            )?;

            let count = (api.TfLiteInterpreterGetOutputTensorCount)(self.interpreter);
            (0..count)
                .map(|index| {
                    let tensor = (api.TfLiteInterpreterGetOutputTensor)(self.interpreter, index);
                    let bytes = float_tensor_bytes(api, tensor)?;
                    let mut output = vec![0.0; bytes / size_of::<f32>()];
                    check(
                        (api.TfLiteTensorCopyToBuffer)(tensor, output.as_mut_ptr().cast(), bytes),
                        "copying output",
                    )?;
                    Ok(output)
                })
                .collect()
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // The interpreter can reference both the delegate and the model until deletion.
        unsafe {
            if !self.interpreter.is_null() {
                (self.api.TfLiteInterpreterDelete)(self.interpreter);
            }
            if !self.delegate.is_null() {
                (self.api.TfLiteXNNPackDelegateDelete)(self.delegate);
            }
            if !self.model.is_null() {
                (self.api.TfLiteModelDelete)(self.model);
            }
        }
    }
}

/// Validates a tensor handle and reports its byte size for the float32 copy API.
unsafe fn float_tensor_bytes(api: &Api, tensor: *const c_void) -> Result<usize, String> {
    if tensor.is_null() || unsafe { (api.TfLiteTensorType)(tensor) } != TFLITE_FLOAT32 {
        return Err("expected a float32 TFLite tensor".to_owned());
    }
    let bytes = unsafe { (api.TfLiteTensorByteSize)(tensor) };
    if !bytes.is_multiple_of(size_of::<f32>()) {
        return Err("invalid size for a float32 TFLite tensor".to_owned());
    }
    Ok(bytes)
}

/// Copies a library-owned string while the function table keeps the library loaded.
unsafe fn copy_c_string(pointer: *const c_char) -> String {
    if pointer.is_null() {
        return "unavailable (TensorFlow Lite runtime returned a null pointer)".to_owned();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

/// Converts a TFLite status code into context identifying the failed operation.
fn check(status: c_int, action: &str) -> Result<(), String> {
    if status == TFLITE_OK {
        Ok(())
    } else {
        Err(format!("TFLite error {status} while {action}"))
    }
}
