use crate::traits::FieldImpl;
use icicle_runtime::{
    errors::eIcicleError, memory::HostOrDeviceSlice, stream::IcicleStreamHandle,
};

#[repr(C)]
#[derive(Debug, Clone)]
pub struct CoefficientAccumulationConfig {
    pub stream_handle: IcicleStreamHandle,
    pub is_data_on_device: bool,
    pub is_async: bool,
}

impl CoefficientAccumulationConfig {
    pub fn default() -> Self {
        Self {
            stream_handle: std::ptr::null_mut(),
            is_data_on_device: false,
            is_async: false,
        }
    }
}

impl Default for CoefficientAccumulationConfig {
    fn default() -> Self {
        Self::default()
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct CoefficientAccumulationData<F> {
    pub c_values: *const F,
    pub m_values: *const F,
    pub res: *const F,
    pub out_buff: *mut F,
    pub nof_coef: u32,
    pub n_coef: u32,
}

impl<F> CoefficientAccumulationData<F> {
    pub fn new(
        c_values: *const F,
        m_values: *const F,
        res: *const F,
        out_buff: *mut F,
        nof_coef: u32,
        n_coef: u32,
    ) -> Self {
        Self {
            c_values,
            m_values,
            res,
            out_buff,
            nof_coef,
            n_coef,
        }
    }
}

/// Trait for coefficient accumulation operations
pub trait CoefficientAccumulationOps<F: FieldImpl> {
    fn coefficient_accumulation(
        data: &CoefficientAccumulationData<F>,
        config: &CoefficientAccumulationConfig,
    ) -> Result<(), eIcicleError>;
}




/// GPU-accelerated coefficient accumulation with mixed types (u32 indices + field values)
/// This function supports the correct types for the CUDA kernel:
/// - c_values, m_values: u32 indices
/// - res, out_buff: field values
// GPU-accelerated version that works with device pointers
pub fn accumulate_coefficients_gpu_device<F>(
    c_values: *const u32,
    m_values: *const u32,
    res: *const F,
    out_buff: *mut F,
    nof_coef: u32,
    n_coef: u32,
    stream: &IcicleStreamHandle,
) -> Result<(), eIcicleError>
where
    F: FieldImpl,
{
    println!("[DEBUG] Starting GPU coefficient accumulation with device pointers");
    println!("[DEBUG] Parameters: nof_coef={}, n_coef={}", nof_coef, n_coef);
    println!("[DEBUG] Device pointers: c_values={:?}, m_values={:?}, res={:?}, out_buff={:?}", 
             c_values, m_values, res, out_buff);

    let data = CoefficientAccumulationData::new(
        c_values as *const F,  // Cast u32* to F* for the data structure
        m_values as *const F,  // Cast u32* to F* for the data structure
        res,
        out_buff,
        nof_coef,
        n_coef,
    );

    let config = CoefficientAccumulationConfig {
        stream_handle: *stream,
        is_data_on_device: true,  // Data is on device - this will use CUDA kernel
        is_async: true,
    };

    // Call the C++ function directly
    extern "C" {
        fn coefficient_accumulation_raw(
            data: *const std::ffi::c_void,
            config: *const std::ffi::c_void,
        ) -> eIcicleError;
    }

    let result = unsafe {
        coefficient_accumulation_raw(
            &data as *const CoefficientAccumulationData<F> as *const std::ffi::c_void,
            &config as *const CoefficientAccumulationConfig as *const std::ffi::c_void,
        )
    };

    if result == eIcicleError::Success {
        Ok(())
    } else {
        Err(result)
    }
}

// Host-based version for fallback (keeps existing function)
pub fn accumulate_coefficients_gpu_mixed<F>(
    c_values: &[u32],
    m_values: &[u32], 
    res: &[F],
    out_buff: &mut [F],
    nof_coef: u32,
    n_coef: u32,
    stream: &IcicleStreamHandle,
) -> Result<(), eIcicleError>
where
    F: FieldImpl,
{
    let data = CoefficientAccumulationData::new(
        c_values.as_ptr() as *const F,  // Cast u32* to F* for the data structure
        m_values.as_ptr() as *const F,  // Cast u32* to F* for the data structure
        res.as_ptr(),
        out_buff.as_mut_ptr(),
        nof_coef,
        n_coef,
    );

    let config = CoefficientAccumulationConfig {
        stream_handle: *stream,
        is_data_on_device: false,  // Data is on host, not device
        is_async: true,
    };

    // Call the C++ function directly
    extern "C" {
        fn coefficient_accumulation_raw(
            data: *const std::ffi::c_void,
            config: *const std::ffi::c_void,
        ) -> eIcicleError;
    }

    let result = unsafe {
        coefficient_accumulation_raw(
            &data as *const CoefficientAccumulationData<F> as *const std::ffi::c_void,
            &config as *const CoefficientAccumulationConfig as *const std::ffi::c_void,
        )
    };

    if result == eIcicleError::Success {
        Ok(())
    } else {
        Err(result)
    }
}

/// Macro to implement coefficient accumulation for a specific field
#[macro_export]
macro_rules! impl_coefficient_accumulation {
    (
      $field_prefix:literal,
      $field_prefix_ident:ident,
      $field:ident,
      $field_config:ident
    ) => {
        mod $field_prefix_ident {
            use super::{$field, $field_config};
            use icicle_runtime::{errors::eIcicleError, memory::HostOrDeviceSlice};

            extern "C" {
                #[link_name = concat!($field_prefix, "_coefficient_accumulation")]
                pub(crate) fn coefficient_accumulation_ffi(
                    data: *const icicle_core::coefficient_accumulation::CoefficientAccumulationData<$field>,
                    config: *const icicle_core::coefficient_accumulation::CoefficientAccumulationConfig,
                ) -> eIcicleError;
            }
        }

        impl icicle_core::coefficient_accumulation::CoefficientAccumulationOps<$field> for $field_config {
            fn coefficient_accumulation(
                data: &icicle_core::coefficient_accumulation::CoefficientAccumulationData<$field>,
                config: &icicle_core::coefficient_accumulation::CoefficientAccumulationConfig,
            ) -> Result<(), eIcicleError> {
                unsafe {
                    $field_prefix_ident::coefficient_accumulation_ffi(
                        data as *const icicle_core::coefficient_accumulation::CoefficientAccumulationData<$field>,
                        config as *const icicle_core::coefficient_accumulation::CoefficientAccumulationConfig,
                    )
                    .wrap()
                }
            }
        }

    };
}