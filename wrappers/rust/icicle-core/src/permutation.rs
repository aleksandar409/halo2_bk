use icicle_runtime::{
    errors::eIcicleError,
    stream::IcicleStreamHandle,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PermutationConfig {
    pub stream: IcicleStreamHandle,
    pub is_async: bool,
    pub is_data_on_device: bool,
}

impl Default for PermutationConfig {
    fn default() -> Self {
        Self {
            stream: std::ptr::null_mut(),
            is_async: false,
            is_data_on_device: true,
        }
    }
}

extern "C" {
    pub fn permutation_evaluation(
        permutation_products: *const *const std::ffi::c_void,
        fixed_cosets: *const std::ffi::c_void,
        advice_cosets: *const std::ffi::c_void,
        instance_cosets: *const std::ffi::c_void,
        perm_cosets: *const *const std::ffi::c_void,
        l0: *const std::ffi::c_void,
        l_last: *const std::ffi::c_void,
        l_active_row: *const std::ffi::c_void,
        column_types: *const i32,
        column_indices: *const i32,
        beta: *const std::ffi::c_void,
        gamma: *const std::ffi::c_void,
        y: *const std::ffi::c_void,
        delta_start: *const std::ffi::c_void,
        extended_omega: *const std::ffi::c_void,
        values: *mut std::ffi::c_void,
        extended_len: u32,
        num_sets: u32,
        chunk_len: u32,
        num_fixed: u32,
        num_advice: u32,
        num_instance: u32,
        rot_scale: u32,
        isize: i32,
        blinding_factors: i32,
        config: *const PermutationConfig,
    ) -> eIcicleError;
}

