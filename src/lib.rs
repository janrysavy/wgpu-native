#![allow(clippy::missing_safety_doc)]

use conv::{
    from_u64_bits, map_adapter_type, map_backend_type, map_bind_group_entry,
    map_bind_group_layout_entry, map_device_descriptor, map_instance_backend_flags,
    map_instance_descriptor, map_pipeline_layout_descriptor, map_query_set_descriptor,
    map_query_set_index, map_sampler_border_color_extras, map_shader_module,
    map_shader_runtime_checks, map_surface, map_surface_configuration, CreateSurfaceParams,
};
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    error,
    ffi::c_void,
    mem::{self},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
};
use utils::{
    get_base_device_limits_from_adapter_limits, make_slice, str_into_string_view,
    string_view_into_label, string_view_into_str, texture_format_has_depth,
};
use wgc::{
    command::{ComputePass, RenderPass},
    resource, Label,
};

use crate::conv::map_primitive_state;

pub mod conv;
pub mod logging;
mod mapped_ranges;
mod report;
pub mod unimplemented;
pub mod utils;

pub mod native {
    #![allow(non_upper_case_globals)]
    #![allow(non_camel_case_types)]
    #![allow(non_snake_case)]
    #![allow(dead_code)]
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

struct Context {
    instance: Arc<wgc::instance::Instance>,
    reports: Arc<report::Reports>,
}

pub struct WGPUAdapterImpl {
    _report: report::Reported,
    context: Arc<Context>,
    resource: Arc<wgc::instance::Adapter>,
}

pub struct WGPUBindGroupImpl {
    _report: report::Reported,
    resource: Arc<wgc::binding_model::BindGroup>,
}

pub struct WGPUBindGroupLayoutImpl {
    _report: report::Reported,
    resource: Arc<wgc::binding_model::BindGroupLayout>,
}

struct BufferData {
    usage: native::WGPUBufferUsage,
    size: u64,
}
pub struct WGPUBufferImpl {
    _report: report::Reported,
    resource: Arc<resource::Buffer>,
    data: BufferData,
    mapped_ranges: Arc<mapped_ranges::MappedRanges>,
}

pub struct WGPUCommandBufferImpl {
    _report: report::Reported,
    resource: Arc<wgc::command::CommandBuffer>,
}

pub struct WGPUCommandEncoderImpl {
    context: Arc<Context>,
    resource: Arc<wgc::command::CommandEncoder>,
}

pub struct WGPUComputePassEncoderImpl {
    encoder: Mutex<ComputePass>,
}

pub struct WGPUComputePipelineImpl {
    _report: report::Reported,
    context: Arc<Context>,
    resource: Arc<wgc::pipeline::ComputePipeline>,
}

pub struct WGPUDeviceImpl {
    lost_by_driver: AtomicBool,
    _report: report::Reported,
    context: Arc<Context>,
    resource: Arc<wgc::device::Device>,
    queue: Arc<QueueState>,
}
impl Drop for WGPUDeviceImpl {
    fn drop(&mut self) {
        // Backend loss can call us while holding core locks. If the callback
        // owned the final reference, polling here would reacquire those locks.
        if !thread::panicking() && !self.lost_by_driver.load(Ordering::Acquire) {
            self.resource.destroy();
            match self.resource.poll(wgt::PollType::wait_indefinitely()) {
                Ok(_) => (),
                Err(err) => log::warn!("Device polling failed on release: {err}"),
            }
        }
    }
}

pub struct WGPUInstanceImpl {
    context: Arc<Context>,
}

pub struct WGPUPipelineLayoutImpl {
    _report: report::Reported,
    resource: Arc<wgc::binding_model::PipelineLayout>,
}

struct QuerySetData {
    query_type: native::WGPUQueryType,
    query_count: u32,
}
pub struct WGPUQuerySetImpl {
    _report: report::Reported,
    resource: Arc<resource::QuerySet>,
    data: QuerySetData,
}

struct QueueState {
    resource: Arc<wgc::device::queue::Queue>,
    _report: report::Reported,
}

pub struct WGPUQueueImpl {
    queue: Arc<QueueState>,
}

pub struct WGPURenderBundleImpl {
    _report: report::Reported,
    resource: Arc<wgc::command::RenderBundle>,
}

pub struct WGPURenderBundleEncoderImpl {
    context: Arc<Context>,
    encoder: Mutex<Box<wgc::command::RenderBundleEncoder>>,
}

pub struct WGPURenderPassEncoderImpl {
    encoder: Mutex<RenderPass>,
}

pub struct WGPURenderPipelineImpl {
    _report: report::Reported,
    context: Arc<Context>,
    resource: Arc<wgc::pipeline::RenderPipeline>,
}

pub struct WGPUSamplerImpl {
    _report: report::Reported,
    resource: Arc<resource::Sampler>,
}

pub struct WGPUShaderModuleImpl {
    _report: report::Reported,
    resource: Arc<wgc::pipeline::ShaderModule>,
}

#[derive(Clone, Copy, Default)]
enum SurfaceState {
    #[default]
    Unconfigured,
    Ready(TextureData),
    Acquired(TextureData),
    Transitioning,
}

pub struct WGPUSurfaceImpl {
    _report: report::Reported,
    context: Arc<Context>,
    resource: Arc<wgc::instance::Surface>,
    state: Mutex<SurfaceState>,
}

#[derive(Copy, Clone)]
struct TextureData {
    usage: native::WGPUTextureUsage,
    dimension: native::WGPUTextureDimension,
    size: native::WGPUExtent3D,
    format: native::WGPUTextureFormat,
    mip_level_count: u32,
    sample_count: u32,
}

pub struct WGPUTextureImpl {
    _report: report::Reported,
    context: Arc<Context>,
    resource: Arc<resource::Texture>,
    data: TextureData,
}

pub struct WGPUTextureViewImpl {
    _report: report::Reported,
    resource: Arc<resource::TextureView>,
}

const NULL_FUTURE: native::WGPUFuture = native::WGPUFuture { id: 0 };
const EMPTY_STRING: native::WGPUStringView = native::WGPUStringView {
    length: 0,
    data: std::ptr::null(),
};

struct DeviceCallback<T> {
    callback: T,
    userdata: utils::Userdata,
}

type UncapturedErrorCallback = DeviceCallback<native::WGPUUncapturedErrorCallback>;
type DeviceLostCallback = DeviceCallback<native::WGPUDeviceLostCallback>;

unsafe extern "C" fn default_uncaptured_error_handler(
    _device: *const native::WGPUDevice,
    _typ: native::WGPUErrorType,
    message: native::WGPUStringView,
    _userdata1: *mut ::std::os::raw::c_void,
    _userdata2: *mut ::std::os::raw::c_void,
) {
    let message = string_view_into_str(message).unwrap_or("");
    log::error!("wgpu uncaptured error: {message}");
}
const DEFAULT_UNCAPTURED_ERROR_HANDLER: UncapturedErrorCallback = UncapturedErrorCallback {
    callback: Some(default_uncaptured_error_handler),
    userdata: utils::Userdata::NULL,
};

unsafe extern "C" fn default_device_lost_handler(
    _device: *const native::WGPUDevice,
    _reason: native::WGPUDeviceLostReason,
    message: native::WGPUStringView,
    _userdata1: *mut ::std::os::raw::c_void,
    _userdata2: *mut ::std::os::raw::c_void,
) {
    let message = string_view_into_str(message).unwrap_or("");
    log::warn!("Device lost: {message}");
}
const DEFAULT_DEVICE_LOST_HANDLER: DeviceLostCallback = DeviceLostCallback {
    callback: Some(default_device_lost_handler),
    userdata: utils::Userdata::NULL,
};

fn map_error_type(error: &wgt::error::Error) -> native::WGPUErrorType {
    match error {
        wgt::error::Error::OutOfMemory { .. } => native::WGPUErrorType_OutOfMemory,
        wgt::error::Error::Validation { .. } => native::WGPUErrorType_Validation,
        wgt::error::Error::Internal { .. } => native::WGPUErrorType_Internal,
    }
}

fn format_error(err: &(impl error::Error + 'static)) -> String {
    let mut output = String::new();
    let mut level = 1;

    fn print_tree(output: &mut String, level: &mut usize, e: &(dyn error::Error + 'static)) {
        let mut print = |e: &(dyn error::Error + 'static)| {
            use std::fmt::Write;
            writeln!(output, "{}{}", " ".repeat(*level * 2), e).unwrap();

            if let Some(e) = e.source() {
                *level += 1;
                print_tree(output, level, e);
                *level -= 1;
            }
        };
        if let Some(multi) = e.downcast_ref::<wgc::error::MultiError>() {
            for e in multi.errors() {
                print(e);
            }
        } else {
            print(e);
        }
    }

    print_tree(&mut output, &mut level, err);

    format!("Validation Error\n\nCaused by:\n{}", output)
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct DescriptorError(String);

impl wgt::error::WebGpuError for DescriptorError {
    fn webgpu_error_type(&self) -> wgt::error::ErrorType {
        wgt::error::ErrorType::Validation
    }
}

// Validate the full chain before downcasting. Every allowed type can occur
// once, so traversal is bounded even when a caller constructs a cycle.
unsafe fn validate_chain<const N: usize>(
    mut next: *const native::WGPUChainedStruct,
    allowed: [native::WGPUSType; N],
) -> Result<(), &'static str> {
    let mut seen = [false; N];
    while let Some(node) = next.as_ref() {
        let index = allowed
            .iter()
            .position(|&tag| tag == node.sType)
            .ok_or("Unsupported extension in descriptor chain")?;
        if std::mem::replace(&mut seen[index], true) {
            return Err("Duplicate extension in descriptor chain");
        }
        next = node.next;
    }
    Ok(())
}

// webgpu.h functions

#[no_mangle]
pub unsafe extern "C" fn wgpuCreateInstance(
    descriptor: Option<&native::WGPUInstanceDescriptor>,
) -> native::WGPUInstance {
    let instance_desc = match descriptor {
        Some(descriptor) => {
            // Timed WaitAny is expressed ONLY via instance limits now
            if !descriptor.requiredLimits.is_null()
                && (*descriptor.requiredLimits).timedWaitAnyMaxCount > 0
            {
                panic!("Unsupported timed WaitAny features specified");
            }

            follow_chain!(map_instance_descriptor(
                (descriptor),
                WGPUSType_InstanceExtras => native::WGPUInstanceExtras
            ))
        }
        None => wgt::InstanceDescriptor::new_without_display_handle(),
    };

    Arc::into_raw(Arc::new(WGPUInstanceImpl {
        context: Arc::new(Context {
            instance: wgc::instance::Instance::new("wgpu", instance_desc, None),
            reports: Arc::default(),
        }),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuGetInstanceLimits(
    limits: Option<&mut native::WGPUInstanceLimits>,
) -> native::WGPUStatus {
    let limits = limits.expect("invalid return pointer \"limits\"");

    // Timed WaitAny is expressed only via limits; unsupported => max count = 0
    limits.timedWaitAnyMaxCount = 0;

    native::WGPUStatus_Success
}

#[no_mangle]
pub unsafe extern "C" fn wgpuGetInstanceFeatures(
    _features: Option<&mut native::WGPUSupportedInstanceFeatures>,
) {
    unimplemented!("wgpuGetInstanceFeatures is not implemented");
}

#[no_mangle]
pub unsafe extern "C" fn wgpuHasInstanceFeature(
    _feature_name: native::WGPUInstanceFeatureName,
) -> native::WGPUBool {
    unimplemented!("wgpuHasInstanceFeature is not implemented");
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSupportedInstanceFeaturesFreeMembers(
    _supported_features: native::WGPUSupportedInstanceFeatures,
) {
    unimplemented!("wgpuSupportedInstanceFeaturesFreeMembers is not implemented");
}

// Adapter methods

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterGetFeatures(
    adapter: native::WGPUAdapter,
    features: Option<&mut native::WGPUSupportedFeatures>,
) -> native::WGPUStatus {
    let adapter_resource = &adapter.as_ref().expect("invalid adapter").resource;
    let adapter_features = adapter_resource.features();
    let features = features.expect("invalid return pointer \"features\"");

    return_features(features, adapter_features);

    native::WGPUStatus_Success
}

fn return_features(native: &mut native::WGPUSupportedFeatures, features: wgt::Features) {
    let temp = conv::features_to_native(features);
    let mut temp = temp.into_boxed_slice();

    native.featureCount = temp.len();
    native.features = temp.as_mut_ptr();

    mem::forget(temp);
}

fn presentation_timestamp(time: wgt::PresentationTimestamp) -> native::WGPUPresentationTimestamp {
    native::WGPUPresentationTimestamp {
        nanoseconds: time.0.try_into().unwrap_or(u64::MAX),
    }
}

#[cfg(test)]
#[test]
fn presentation_timestamp_rejects_unrepresentable_samples() {
    let ns = |time| presentation_timestamp(wgt::PresentationTimestamp(time)).nanoseconds;
    assert_eq!(ns(0), 0);
    assert_eq!(ns(u128::from(u64::MAX) - 1), u64::MAX - 1);
    assert_eq!(ns(1 << 64), u64::MAX);
    assert_eq!(
        presentation_timestamp(wgt::PresentationTimestamp::INVALID_TIMESTAMP).nanoseconds,
        u64::MAX
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterGetPresentationTimestamp(
    adapter: native::WGPUAdapter,
) -> native::WGPUPresentationTimestamp {
    let adapter = adapter.as_ref().expect("invalid adapter");
    presentation_timestamp(adapter.resource.get_presentation_timestamp())
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterGetLimits(
    adapter: native::WGPUAdapter,
    limits: Option<&mut native::WGPULimits>,
) -> native::WGPUBool {
    let adapter_resource = &adapter.as_ref().expect("invalid adapter").resource;
    let limits = limits.expect("invalid return pointer \"limits\"");

    let wgt_limits = adapter_resource.limits();
    conv::write_limits_struct(wgt_limits.clone(), limits);

    true as native::WGPUBool // indicates that we can fill WGPUChainedStructOut
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterGetInfo(
    adapter: native::WGPUAdapter,
    info: Option<&mut native::WGPUAdapterInfo>,
) -> native::WGPUStatus {
    let adapter = adapter.as_ref().expect("invalid adapter");
    let info = info.expect("invalid return pointer \"info\"");
    let adapter_resource = &adapter.resource;

    let result = adapter_resource.get_info();

    info.vendor = utils::str_into_owned_string_view(&result.driver);
    info.architecture = EMPTY_STRING; // TODO(webgpu.h)
    info.device = utils::str_into_owned_string_view(&result.name);
    info.description = utils::str_into_owned_string_view(&result.driver_info);
    info.backendType = map_backend_type(result.backend);
    info.adapterType = map_adapter_type(result.device_type);
    info.vendorID = result.vendor;
    info.deviceID = result.device;

    native::WGPUStatus_Success
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterHasFeature(
    adapter: native::WGPUAdapter,
    feature: native::WGPUFeatureName,
) -> native::WGPUBool {
    let adapter_resource = &adapter.as_ref().expect("invalid adapter").resource;
    let adapter_features = adapter_resource.features();

    let feature = match conv::map_feature(feature) {
        Some(feature) => feature,
        None => return false as native::WGPUBool,
    };

    adapter_features.contains(feature) as native::WGPUBool
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterInfoFreeMembers(adapter_info: native::WGPUAdapterInfo) {
    utils::drop_string_view(adapter_info.vendor);
    utils::drop_string_view(adapter_info.architecture);
    utils::drop_string_view(adapter_info.device);
    utils::drop_string_view(adapter_info.description);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterRequestDevice(
    adapter: native::WGPUAdapter,
    descriptor: Option<&native::WGPUDeviceDescriptor>,
    callback_info: native::WGPURequestDeviceCallbackInfo,
) -> native::WGPUFuture {
    let (adapter_resource, context) = {
        let adapter = adapter.as_ref().expect("invalid adapter");
        (adapter.resource.clone(), &adapter.context)
    };
    let callback = callback_info.callback.expect("invalid callback");

    let adapter_limits = adapter_resource.limits();
    let base_limits = get_base_device_limits_from_adapter_limits(&adapter_limits);

    let (descriptor, device_lost_handler) = match descriptor {
        Some(descriptor) => {
            let desc = (|| {
                validate_chain(
                    descriptor.nextInChain,
                    [
                        native::WGPUSType_DeviceExtras,
                        native::WGPUSType_DeviceMemoryHintExtras,
                        native::WGPUSType_ExperimentalFeatures,
                    ],
                )?;
                if let Some(limits) = descriptor.requiredLimits.as_ref() {
                    validate_chain(limits.nextInChain, [native::WGPUSType_NativeLimits])?;
                }
                follow_chain!(
                    map_device_descriptor((descriptor, base_limits),
                    WGPUSType_DeviceMemoryHintExtras => native::WGPUDeviceMemoryHintExtras,
                    WGPUSType_ExperimentalFeatures => native::WGPUExperimentalFeatures)
                )
                .map_err(|feature| format!("Unsupported required feature {feature:#x}"))
            })();
            let device_lost_handler = DeviceLostCallback {
                callback: descriptor.deviceLostCallbackInfo.callback,
                userdata: new_userdata!(descriptor.deviceLostCallbackInfo),
            };
            (desc, device_lost_handler)
        }
        None => (
            Ok((
                wgt::DeviceDescriptor {
                    required_limits: base_limits,
                    ..Default::default()
                },
                None,
            )),
            DEFAULT_DEVICE_LOST_HANDLER,
        ),
    };
    let result = descriptor.and_then(|(desc, error_callback)| {
        adapter_resource
            .request_device(&desc)
            .map(|pair| (pair, error_callback))
            .map_err(|error| format_error(&error))
    });
    match result {
        Ok(((device_resource, queue_resource), error_callback)) => {
            let device_impl = Arc::new(WGPUDeviceImpl {
                lost_by_driver: AtomicBool::new(false),
                _report: context.reports.track(report::Kind::Device),
                context: context.clone(),
                resource: device_resource,
                queue: Arc::new(QueueState {
                    resource: queue_resource,
                    _report: context.reports.track(report::Kind::Queue),
                }),
            });
            let error_callback = error_callback.unwrap_or(DEFAULT_UNCAPTURED_ERROR_HANDLER);
            // The loss notification lets clients free uncaptured-error userdata.
            // Drain in-flight spontaneous calls before issuing that notification.
            let error_gate = Arc::new(Mutex::new(()));
            let loss_gate = error_gate.clone();
            let weak_device = Arc::downgrade(&device_impl);
            device_impl
                .resource
                .on_uncaptured_error(Arc::new(move |error: wgt::error::Error| {
                    if let Some(callback) = error_callback.callback {
                        let Some(device) = weak_device.upgrade() else {
                            return;
                        };
                        let _gate = error_gate.lock();
                        if !device.resource.is_valid() {
                            return;
                        }
                        let handle = Arc::as_ptr(&device);
                        let message = error.to_string();
                        unsafe {
                            callback(
                                &handle,
                                map_error_type(&error),
                                str_into_string_view(&message),
                                error_callback.userdata.get_1(),
                                error_callback.userdata.get_2(),
                            );
                        }
                    }
                }));
            let weak_device = Arc::downgrade(&device_impl);
            device_impl
                .resource
                .set_device_lost_closure(Box::new(move |reason, message| {
                    drop(loss_gate.lock());
                    let device = weak_device.upgrade();
                    if matches!(reason, wgt::DeviceLostReason::Unknown) {
                        if let Some(device) = &device {
                            device.lost_by_driver.store(true, Ordering::Release);
                        }
                    }
                    if let Some(callback) = device_lost_handler.callback {
                        let handle = device.as_ref().map_or(std::ptr::null(), Arc::as_ptr);
                        let reason = match reason {
                            wgt::DeviceLostReason::Unknown => native::WGPUDeviceLostReason_Unknown,
                            wgt::DeviceLostReason::Destroyed => {
                                native::WGPUDeviceLostReason_Destroyed
                            }
                        };
                        unsafe {
                            callback(
                                &handle,
                                reason,
                                str_into_string_view(&message),
                                device_lost_handler.userdata.get_1(),
                                device_lost_handler.userdata.get_2(),
                            );
                        }
                    }
                }));
            let device = Arc::into_raw(device_impl);

            callback(
                native::WGPURequestDeviceStatus_Success,
                device,
                EMPTY_STRING,
                callback_info.userdata1,
                callback_info.userdata2,
            );
        }
        Err(message) => {
            if let Some(lost) = device_lost_handler.callback {
                lost(
                    &std::ptr::null(),
                    native::WGPUDeviceLostReason_FailedCreation,
                    str_into_string_view(&message),
                    device_lost_handler.userdata.get_1(),
                    device_lost_handler.userdata.get_2(),
                );
            }
            callback(
                native::WGPURequestDeviceStatus_Error,
                std::ptr::null_mut(),
                str_into_string_view(&message),
                callback_info.userdata1,
                callback_info.userdata2,
            );
        }
    };

    NULL_FUTURE
}

#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterAddRef(adapter: native::WGPUAdapter) {
    assert!(!adapter.is_null(), "invalid adapter");
    Arc::increment_strong_count(adapter);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuAdapterRelease(adapter: native::WGPUAdapter) {
    assert!(!adapter.is_null(), "invalid adapter");
    Arc::decrement_strong_count(adapter);
}

// BindGroup methods

#[no_mangle]
pub unsafe extern "C" fn wgpuBindGroupAddRef(bind_group: native::WGPUBindGroup) {
    assert!(!bind_group.is_null(), "invalid bind group");
    Arc::increment_strong_count(bind_group);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuBindGroupRelease(bind_group: native::WGPUBindGroup) {
    assert!(!bind_group.is_null(), "invalid bind group");
    Arc::decrement_strong_count(bind_group);
}

// BindGroupLayout methods

#[no_mangle]
pub unsafe extern "C" fn wgpuBindGroupLayoutAddRef(bind_group_layout: native::WGPUBindGroupLayout) {
    assert!(!bind_group_layout.is_null(), "invalid bind group layout");
    Arc::increment_strong_count(bind_group_layout);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuBindGroupLayoutRelease(
    bind_group_layout: native::WGPUBindGroupLayout,
) {
    assert!(!bind_group_layout.is_null(), "invalid bind group layout");
    Arc::decrement_strong_count(bind_group_layout);
}

// Buffer methods

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferGetMapState(
    buffer: native::WGPUBuffer,
) -> native::WGPUBufferMapState {
    buffer
        .as_ref()
        .expect("invalid buffer")
        .mapped_ranges
        .status()
}

unsafe fn copy_mapped_range(
    buffer: native::WGPUBuffer,
    offset: usize,
    data: *mut c_void,
    size: usize,
    write: bool,
) -> native::WGPUStatus {
    let buffer = buffer.as_ref().expect("invalid buffer");
    if size == conv::WGPU_WHOLE_MAP_SIZE
        || data.is_null()
        || !buffer
            .mapped_ranges
            .copy(&buffer.resource, offset, data.cast(), size, write)
    {
        log::warn!("Failed to copy mapped range");
        return native::WGPUStatus_Error;
    }
    native::WGPUStatus_Success
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferReadMappedRange(
    buffer: native::WGPUBuffer,
    offset: usize,
    data: *mut c_void,
    size: usize,
) -> native::WGPUStatus {
    copy_mapped_range(buffer, offset, data, size, false)
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferWriteMappedRange(
    buffer: native::WGPUBuffer,
    offset: usize,
    data: *const c_void,
    size: usize,
) -> native::WGPUStatus {
    copy_mapped_range(buffer, offset, data.cast_mut(), size, true)
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferDestroy(buffer: native::WGPUBuffer) {
    let buffer = buffer.as_ref().expect("invalid buffer");
    buffer
        .mapped_ranges
        .clone()
        .destroy(&buffer.resource.clone());
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferGetConstMappedRange(
    buffer: native::WGPUBuffer,
    offset: usize,
    size: usize,
) -> *const u8 {
    let buffer = buffer.as_ref().expect("invalid buffer");
    buffer.mapped_ranges.get(
        &buffer.resource,
        offset,
        (size != conv::WGPU_WHOLE_MAP_SIZE).then_some(size),
        false,
    )
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferGetMappedRange(
    buffer: native::WGPUBuffer,
    offset: usize,
    size: usize,
) -> *mut u8 {
    let buffer = buffer.as_ref().expect("invalid buffer");
    buffer.mapped_ranges.get(
        &buffer.resource,
        offset,
        (size != conv::WGPU_WHOLE_MAP_SIZE).then_some(size),
        true,
    )
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferGetSize(buffer: native::WGPUBuffer) -> u64 {
    let buffer = buffer.as_ref().expect("invalid buffer");
    buffer.data.size
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferGetUsage(buffer: native::WGPUBuffer) -> native::WGPUBufferUsage {
    let buffer = buffer.as_ref().expect("invalid buffer");
    buffer.data.usage
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferMapAsync(
    buffer: native::WGPUBuffer,
    mode: native::WGPUMapMode,
    offset: usize,
    size: usize,
    callback_info: native::WGPUBufferMapCallbackInfo,
) -> native::WGPUFuture {
    let buffer = buffer.as_ref().expect("invalid buffer");
    let buffer_resource = buffer.resource.clone();
    let registration = buffer.mapped_ranges.clone();
    registration.operate(|| {
        let ranges = registration.clone();
        let epoch = ranges.begin_map();
        let callback = callback_info.callback.expect("invalid callback");
        let userdata = new_userdata!(callback_info);

        let callback = Box::new(move |result: resource::BufferAccessResult| {
            let completion = ranges.clone();
            ranges.dispatch(move || {
                let result = if completion.complete_map(epoch, offset, result.is_ok()) {
                    result
                } else {
                    Err(resource::BufferAccessError::MapAborted)
                };
                let (status, message) = match result {
                    Ok(_) => (native::WGPUMapAsyncStatus_Success, String::new()),
                    Err(cause) => {
                        let status = match cause {
                            resource::BufferAccessError::MapAborted => {
                                native::WGPUMapAsyncStatus_Aborted
                            }
                            _ => native::WGPUMapAsyncStatus_Error,
                        };
                        (status, format_error(&cause))
                    }
                };
                callback(
                    status,
                    str_into_string_view(&message),
                    userdata.get_1(),
                    userdata.get_2(),
                );
            });
        });
        let map_mode =
            resource::MapModeFlags::from_bits_retain(u32::try_from(mode).unwrap_or(u32::MAX));
        buffer_resource.map_async(
            map_mode,
            offset as wgt::BufferAddress,
            match size {
                conv::WGPU_WHOLE_MAP_SIZE => None,
                _ => Some(size as wgt::BufferAddress),
            },
            Some(callback),
        );
    });

    NULL_FUTURE
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferUnmap(buffer: native::WGPUBuffer) {
    let buffer = buffer.as_ref().expect("invalid buffer");
    buffer.mapped_ranges.clone().unmap(&buffer.resource.clone());
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBufferAddRef(buffer: native::WGPUBuffer) {
    assert!(!buffer.is_null(), "invalid buffer");
    Arc::increment_strong_count(buffer);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuBufferRelease(buffer: native::WGPUBuffer) {
    assert!(!buffer.is_null(), "invalid buffer");
    Arc::decrement_strong_count(buffer);
}

// CommandBuffer methods

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandBufferAddRef(command_buffer: native::WGPUCommandBuffer) {
    assert!(!command_buffer.is_null(), "invalid command buffer");
    Arc::increment_strong_count(command_buffer);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuCommandBufferRelease(command_buffer: native::WGPUCommandBuffer) {
    assert!(!command_buffer.is_null(), "invalid command buffer");
    Arc::decrement_strong_count(command_buffer);
}

// CommandEncoder methods

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderBeginComputePass(
    command_encoder: native::WGPUCommandEncoder,
    descriptor: Option<&native::WGPUComputePassDescriptor>,
) -> native::WGPUComputePassEncoder {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    let timestamp_writes = descriptor.and_then(|descriptor| {
        descriptor.timestampWrites.as_ref().map(|timestamp_write| {
            wgc::command::PassTimestampWrites {
                query_set: timestamp_write
                    .querySet
                    .as_ref()
                    .expect("invalid query set in timestamp writes")
                    .resource
                    .clone(),
                beginning_of_pass_write_index: map_query_set_index(
                    timestamp_write.beginningOfPassWriteIndex,
                ),
                end_of_pass_write_index: map_query_set_index(timestamp_write.endOfPassWriteIndex),
            }
        })
    });

    let desc = match descriptor {
        Some(descriptor) => wgc::command::ComputePassDescriptor {
            label: string_view_into_label(descriptor.label),
            timestamp_writes,
        },
        None => wgc::command::ComputePassDescriptor {
            label: Label::default(),
            timestamp_writes,
        },
    };

    let pass = command_encoder_resource.begin_compute_pass(&desc);
    Arc::into_raw(Arc::new(WGPUComputePassEncoderImpl {
        encoder: Mutex::new(pass),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderBeginRenderPass(
    command_encoder: native::WGPUCommandEncoder,
    descriptor: Option<&native::WGPURenderPassDescriptor>,
) -> native::WGPURenderPassEncoder {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;
    let descriptor = descriptor.expect("invalid descriptor");

    let depth_stencil_attachment = descriptor.depthStencilAttachment.as_ref().map(|desc| {
        wgc::command::RenderPassDepthStencilAttachment {
            view: desc
                .view
                .as_ref()
                .expect("invalid texture view for depth stencil attachment")
                .resource
                .clone(),
            depth: wgc::command::PassChannel {
                load_op: conv::map_load_op(desc.depthLoadOp, Some(desc.depthClearValue)),
                store_op: conv::map_store_op(desc.depthStoreOp),
                read_only: desc.depthReadOnly != 0,
            },
            stencil: wgc::command::PassChannel {
                load_op: conv::map_load_op(desc.stencilLoadOp, Some(desc.stencilClearValue)),
                store_op: conv::map_store_op(desc.stencilStoreOp),
                read_only: desc.stencilReadOnly != 0,
            },
        }
    });

    let timestamp_writes = descriptor.timestampWrites.as_ref().map(|timestamp_write| {
        wgc::command::PassTimestampWrites {
            query_set: timestamp_write
                .querySet
                .as_ref()
                .expect("invalid query set in timestamp writes")
                .resource
                .clone(),
            beginning_of_pass_write_index: map_query_set_index(
                timestamp_write.beginningOfPassWriteIndex,
            ),
            end_of_pass_write_index: map_query_set_index(timestamp_write.endOfPassWriteIndex),
        }
    });

    let desc = wgc::command::ResolvedRenderPassDescriptor {
        label: string_view_into_label(descriptor.label),
        color_attachments: Cow::Owned(
            make_slice(descriptor.colorAttachments, descriptor.colorAttachmentCount)
                .iter()
                .map(|color_attachment| {
                    if color_attachment.depthSlice != native::WGPU_DEPTH_SLICE_UNDEFINED {
                        log::warn!("Depth slice on color attachments is not implemented");
                    }

                    color_attachment.view.as_ref().map(|view| {
                        wgc::command::RenderPassColorAttachment {
                            view: view.resource.clone(),
                            resolve_target: color_attachment
                                .resolveTarget
                                .as_ref()
                                .map(|v| v.resource.clone()),
                            load_op: conv::map_load_op(
                                color_attachment.loadOp,
                                conv::map_color(&color_attachment.clearValue),
                            )
                            .expect("invalid load op for render pass color attachment"),
                            store_op: conv::map_store_op(color_attachment.storeOp)
                                .expect("invalid store op for render pass color attachment"),
                            depth_slice: (color_attachment.depthSlice
                                != native::WGPU_DEPTH_SLICE_UNDEFINED)
                                .then_some(color_attachment.depthSlice),
                        }
                    })
                })
                .collect(),
        ),
        depth_stencil_attachment,
        timestamp_writes,
        occlusion_query_set: descriptor
            .occlusionQuerySet
            .as_ref()
            .map(|v| v.resource.clone()),
        multiview_mask: None,
    };

    let pass = command_encoder_resource.begin_render_pass(desc);
    Arc::into_raw(Arc::new(WGPURenderPassEncoderImpl {
        encoder: Mutex::new(pass),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderClearBuffer(
    command_encoder: native::WGPUCommandEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    size: u64,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;
    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();

    command_encoder_resource.clear_buffer(
        buffer_resource,
        offset,
        (size != conv::WGPU_WHOLE_SIZE).then_some(size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderClearTexture(
    command_encoder: native::WGPUCommandEncoder,
    texture: native::WGPUTexture,
    range: Option<&native::WGPUImageSubresourceRange>,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;
    let texture_resource = texture.as_ref().expect("invalid texture").resource.clone();

    let subresource_range = match range {
        Some(range) => wgt::ImageSubresourceRange {
            aspect: conv::map_texture_aspect(range.aspect).unwrap_or(wgt::TextureAspect::All),
            base_mip_level: range.baseMipLevel,
            mip_level_count: match range.mipLevelCount {
                0 => panic!("invalid mipLevelCount"),
                native::WGPU_MIP_LEVEL_COUNT_UNDEFINED => None,
                _ => Some(range.mipLevelCount),
            },
            base_array_layer: range.baseArrayLayer,
            array_layer_count: match range.arrayLayerCount {
                0 => panic!("invalid arrayLayerCount"),
                native::WGPU_ARRAY_LAYER_COUNT_UNDEFINED => None,
                _ => Some(range.arrayLayerCount),
            },
        },
        None => wgt::ImageSubresourceRange::default(),
    };

    command_encoder_resource.clear_texture(texture_resource, &subresource_range);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderCopyBufferToBuffer(
    command_encoder: native::WGPUCommandEncoder,
    source: native::WGPUBuffer,
    source_offset: u64,
    destination: native::WGPUBuffer,
    destination_offset: u64,
    size: u64,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;
    let source_buffer_resource = source.as_ref().expect("invalid source").resource.clone();
    let destination_buffer_resource = destination
        .as_ref()
        .expect("invalid destination")
        .resource
        .clone();

    command_encoder_resource.copy_buffer_to_buffer(
        source_buffer_resource,
        source_offset,
        destination_buffer_resource,
        destination_offset,
        Some(size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderCopyBufferToTexture(
    command_encoder: native::WGPUCommandEncoder,
    source: Option<&native::WGPUTexelCopyBufferInfo>,
    destination: Option<&native::WGPUTexelCopyTextureInfo>,
    copy_size: Option<&native::WGPUExtent3D>,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    command_encoder_resource.copy_buffer_to_texture(
        &conv::map_image_copy_buffer(source.expect("invalid source")),
        &conv::map_image_copy_texture(destination.expect("invalid destination")),
        &conv::map_extent3d(copy_size.expect("invalid copy size")),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderCopyTextureToBuffer(
    command_encoder: native::WGPUCommandEncoder,
    source: Option<&native::WGPUTexelCopyTextureInfo>,
    destination: Option<&native::WGPUTexelCopyBufferInfo>,
    copy_size: Option<&native::WGPUExtent3D>,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    command_encoder_resource.copy_texture_to_buffer(
        &conv::map_image_copy_texture(source.expect("invalid source")),
        &conv::map_image_copy_buffer(destination.expect("invalid destination")),
        &conv::map_extent3d(copy_size.expect("invalid copy size")),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderCopyTextureToTexture(
    command_encoder: native::WGPUCommandEncoder,
    source: Option<&native::WGPUTexelCopyTextureInfo>,
    destination: Option<&native::WGPUTexelCopyTextureInfo>,
    copy_size: Option<&native::WGPUExtent3D>,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    command_encoder_resource.copy_texture_to_texture(
        &conv::map_image_copy_texture(source.expect("invalid source")),
        &conv::map_image_copy_texture(destination.expect("invalid destination")),
        &conv::map_extent3d(copy_size.expect("invalid copy size")),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderFinish(
    command_encoder: native::WGPUCommandEncoder,
    descriptor: Option<&native::WGPUCommandBufferDescriptor>,
) -> native::WGPUCommandBuffer {
    let command_encoder = command_encoder.as_ref().expect("invalid command encoder");
    let (command_encoder_resource, context) =
        (command_encoder.resource.clone(), &command_encoder.context);

    let desc = match descriptor {
        Some(descriptor) => wgt::CommandBufferDescriptor {
            label: string_view_into_label(descriptor.label),
        },
        None => wgt::CommandBufferDescriptor::default(),
    };

    let command_buffer_resource = command_encoder_resource.finish(&desc);

    Arc::into_raw(Arc::new(WGPUCommandBufferImpl {
        _report: context.reports.track(report::Kind::CommandBuffer),
        resource: command_buffer_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderInsertDebugMarker(
    command_encoder: native::WGPUCommandEncoder,
    marker_label: native::WGPUStringView,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    command_encoder_resource.insert_debug_marker(string_view_into_str(marker_label).unwrap_or(""));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderPopDebugGroup(
    command_encoder: native::WGPUCommandEncoder,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    command_encoder_resource.pop_debug_group();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderPushDebugGroup(
    command_encoder: native::WGPUCommandEncoder,
    group_label: native::WGPUStringView,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;

    command_encoder_resource.push_debug_group(string_view_into_str(group_label).unwrap_or(""));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderResolveQuerySet(
    command_encoder: native::WGPUCommandEncoder,
    query_set: native::WGPUQuerySet,
    first_query: u32,
    query_count: u32,
    destination: native::WGPUBuffer,
    destination_offset: u64,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;
    let query_set_resource = query_set
        .as_ref()
        .expect("invalid query set")
        .resource
        .clone();
    let destination_buffer_resource = destination
        .as_ref()
        .expect("invalid destination")
        .resource
        .clone();

    command_encoder_resource.resolve_query_set(
        query_set_resource,
        first_query,
        query_count,
        destination_buffer_resource,
        destination_offset,
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderWriteTimestamp(
    command_encoder: native::WGPUCommandEncoder,
    query_set: native::WGPUQuerySet,
    query_index: u32,
) {
    let command_encoder_resource = &command_encoder
        .as_ref()
        .expect("invalid command encoder")
        .resource;
    let query_set_resource = query_set
        .as_ref()
        .expect("invalid query set")
        .resource
        .clone();

    command_encoder_resource.write_timestamp(query_set_resource, query_index);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderAddRef(command_encoder: native::WGPUCommandEncoder) {
    assert!(!command_encoder.is_null(), "invalid command encoder");
    Arc::increment_strong_count(command_encoder);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderRelease(command_encoder: native::WGPUCommandEncoder) {
    assert!(!command_encoder.is_null(), "invalid command encoder");
    Arc::decrement_strong_count(command_encoder);
}

// ComputePassEncoder methods

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderDispatchWorkgroups(
    pass: native::WGPUComputePassEncoder,
    workgroup_count_x: u32,
    workgroup_count_y: u32,
    workgroup_count_z: u32,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.dispatch_workgroups(workgroup_count_x, workgroup_count_y, workgroup_count_z);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderDispatchWorkgroupsIndirect(
    pass: native::WGPUComputePassEncoder,
    indirect_buffer: native::WGPUBuffer,
    indirect_offset: u64,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let indirect_buffer_resource = indirect_buffer
        .as_ref()
        .expect("invalid indirect buffer")
        .resource
        .clone();

    let mut encoder = pass.encoder.lock();

    encoder.dispatch_workgroups_indirect(indirect_buffer_resource, indirect_offset);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderEnd(pass: native::WGPUComputePassEncoder) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.end();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderInsertDebugMarker(
    pass: native::WGPUComputePassEncoder,
    marker_label: native::WGPUStringView,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.insert_debug_marker(string_view_into_str(marker_label).unwrap_or(""), 0);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderPopDebugGroup(pass: native::WGPUComputePassEncoder) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.pop_debug_group();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderPushDebugGroup(
    pass: native::WGPUComputePassEncoder,
    group_label: native::WGPUStringView,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.push_debug_group(string_view_into_str(group_label).unwrap_or(""), 0);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderSetBindGroup(
    pass: native::WGPUComputePassEncoder,
    group_index: u32,
    bind_group: native::WGPUBindGroup,
    dynamic_offset_count: usize,
    dynamic_offsets: *const u32,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let bind_group_resource = bind_group.as_ref().map(|bg| bg.resource.clone());
    let mut encoder = pass.encoder.lock();

    encoder.set_bind_group(
        group_index,
        bind_group_resource,
        make_slice(dynamic_offsets, dynamic_offset_count),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderSetPipeline(
    pass: native::WGPUComputePassEncoder,
    compute_pipeline: native::WGPUComputePipeline,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let compute_pipeline_resource = compute_pipeline
        .as_ref()
        .expect("invalid compute pipeline")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.set_pipeline(compute_pipeline_resource);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderAddRef(
    compute_pass_encoder: native::WGPUComputePassEncoder,
) {
    assert!(
        !compute_pass_encoder.is_null(),
        "invalid command pass encoder"
    );
    Arc::increment_strong_count(compute_pass_encoder);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderRelease(
    compute_pass_encoder: native::WGPUComputePassEncoder,
) {
    assert!(
        !compute_pass_encoder.is_null(),
        "invalid command pass encoder"
    );
    Arc::decrement_strong_count(compute_pass_encoder);
}

// ComputePipeline methods

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePipelineGetBindGroupLayout(
    pipeline: native::WGPUComputePipeline,
    group_index: u32,
) -> native::WGPUBindGroupLayout {
    let (pipeline_resource, context) = {
        let pipeline = pipeline.as_ref().expect("invalid pipeline");
        (pipeline.resource.clone(), &pipeline.context)
    };

    let bind_group_layout_resource = pipeline_resource.get_bind_group_layout(group_index);

    Arc::into_raw(Arc::new(WGPUBindGroupLayoutImpl {
        _report: context.reports.track(report::Kind::BindGroupLayout),
        resource: bind_group_layout_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePipelineAddRef(compute_pipeline: native::WGPUComputePipeline) {
    assert!(!compute_pipeline.is_null(), "invalid command pipeline");
    Arc::increment_strong_count(compute_pipeline);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuComputePipelineRelease(compute_pipeline: native::WGPUComputePipeline) {
    assert!(!compute_pipeline.is_null(), "invalid command pipeline");
    Arc::decrement_strong_count(compute_pipeline);
}

// Device methods

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateBindGroup(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUBindGroupDescriptor>,
) -> native::WGPUBindGroup {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");
    let bind_group_layout_resource = descriptor
        .layout
        .as_ref()
        .expect("invalid bind group layout for bind group descriptor")
        .resource
        .clone();

    let entries = make_slice(descriptor.entries, descriptor.entryCount)
        .iter()
        .map(|entry| {
            follow_chain!(map_bind_group_entry((entry),
                WGPUSType_BindGroupEntryExtras => native::WGPUBindGroupEntryExtras)
            )
        })
        .collect::<Vec<_>>();

    let desc = wgc::binding_model::BindGroupDescriptor {
        label: string_view_into_label(descriptor.label),
        layout: bind_group_layout_resource,
        entries: Cow::Borrowed(&entries),
    };
    let bind_group_resource = device_resource.create_bind_group(&desc);

    Arc::into_raw(Arc::new(WGPUBindGroupImpl {
        _report: context.reports.track(report::Kind::BindGroup),
        resource: bind_group_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateBindGroupLayout(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUBindGroupLayoutDescriptor>,
) -> native::WGPUBindGroupLayout {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let entries = make_slice(descriptor.entries, descriptor.entryCount)
        .iter()
        .map(|entry| {
            follow_chain!(map_bind_group_layout_entry((entry),
                WGPUSType_BindGroupLayoutEntryExtras => native::WGPUBindGroupLayoutEntryExtras)
            )
        })
        .collect::<Vec<_>>();

    let desc = wgc::binding_model::BindGroupLayoutDescriptor {
        label: string_view_into_label(descriptor.label),
        entries: Cow::Borrowed(&entries),
    };
    let bind_group_layout_resource = device_resource.create_bind_group_layout(&desc);

    Arc::into_raw(Arc::new(WGPUBindGroupLayoutImpl {
        _report: context.reports.track(report::Kind::BindGroupLayout),
        resource: bind_group_layout_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateBuffer(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUBufferDescriptor>,
) -> native::WGPUBuffer {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let desc = wgt::BufferDescriptor {
        label: string_view_into_label(descriptor.label),
        size: descriptor.size,
        usage: wgt::BufferUsages::from_bits(wgt::BufferUsagesBits([
            u32::try_from(descriptor.usage).expect("invalid buffer usage"),
            0,
        ]))
        .expect("invalid buffer usage"),
        mapped_at_creation: descriptor.mappedAtCreation != 0,
    };

    let buffer_resource = device_resource.create_buffer(&desc);

    Arc::into_raw(Arc::new(WGPUBufferImpl {
        _report: context.reports.track(report::Kind::Buffer),
        resource: buffer_resource,
        mapped_ranges: Arc::new(mapped_ranges::MappedRanges::new(
            desc.mapped_at_creation,
            &device_resource,
        )),
        data: BufferData {
            usage: descriptor.usage,
            size: descriptor.size,
        },
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateCommandEncoder(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUCommandEncoderDescriptor>,
) -> native::WGPUCommandEncoder {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let desc = match descriptor {
        Some(descriptor) => wgt::CommandEncoderDescriptor {
            label: string_view_into_label(descriptor.label),
        },
        None => wgt::CommandEncoderDescriptor::default(),
    };
    let command_encoder_resource = device_resource.create_command_encoder(&desc);

    Arc::into_raw(Arc::new(WGPUCommandEncoderImpl {
        context: context.clone(),
        resource: command_encoder_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateComputePipeline(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUComputePipelineDescriptor>,
) -> native::WGPUComputePipeline {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let desc = wgc::pipeline::ComputePipelineDescriptor {
        label: string_view_into_label(descriptor.label),
        layout: descriptor.layout.as_ref().map(|v| v.resource.clone()),
        stage: wgc::pipeline::ProgrammableStageDescriptor {
            module: descriptor
                .compute
                .module
                .as_ref()
                .expect("invalid compute shader module for compute pipeline descriptor")
                .resource
                .clone(),
            entry_point: string_view_into_label(descriptor.compute.entryPoint),
            constants: make_slice(
                descriptor.compute.constants,
                descriptor.compute.constantCount,
            )
            .iter()
            .map(|entry| {
                (
                    string_view_into_str(entry.key).unwrap_or("").to_string(),
                    entry.value,
                )
            })
            .collect(),
            // TODO(wgpu.h)
            zero_initialize_workgroup_memory: false,
        },
        // TODO(wgpu.h)
        cache: None,
    };

    let compute_pipeline_resource = device_resource.create_compute_pipeline(desc);

    Arc::into_raw(Arc::new(WGPUComputePipelineImpl {
        _report: context.reports.track(report::Kind::ComputePipeline),
        context: context.clone(),
        resource: compute_pipeline_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreatePipelineLayout(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUPipelineLayoutDescriptor>,
) -> native::WGPUPipelineLayout {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let desc = map_pipeline_layout_descriptor(descriptor);
    let pipeline_layout_resource = device_resource.create_pipeline_layout(&desc);

    Arc::into_raw(Arc::new(WGPUPipelineLayoutImpl {
        _report: context.reports.track(report::Kind::PipelineLayout),
        resource: pipeline_layout_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateQuerySet(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUQuerySetDescriptor>,
) -> native::WGPUQuerySet {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid query set descriptor");

    let desc = follow_chain!(
        map_query_set_descriptor(
            (descriptor),
            WGPUSType_QuerySetDescriptorExtras => native::WGPUQuerySetDescriptorExtras)
    );

    let query_set_resource = device_resource.create_query_set(&desc);

    Arc::into_raw(Arc::new(WGPUQuerySetImpl {
        _report: context.reports.track(report::Kind::QuerySet),
        resource: query_set_resource,
        data: QuerySetData {
            query_type: descriptor.type_,
            query_count: descriptor.count,
        },
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateRenderBundleEncoder(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPURenderBundleEncoderDescriptor>,
) -> native::WGPURenderBundleEncoder {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let desc = wgc::command::RenderBundleEncoderDescriptor {
        label: string_view_into_label(descriptor.label),
        color_formats: make_slice(descriptor.colorFormats, descriptor.colorFormatCount)
            .iter()
            .map(|format| conv::map_texture_format(*format))
            .collect(),
        depth_stencil: conv::map_texture_format(descriptor.depthStencilFormat).map(|format| {
            wgt::RenderBundleDepthStencil {
                format,
                depth_read_only: descriptor.depthReadOnly != 0,
                stencil_read_only: descriptor.stencilReadOnly != 0,
            }
        }),
        sample_count: descriptor.sampleCount,
        multiview: None,
    };

    let encoder = device_resource.create_render_bundle_encoder(&desc);
    Arc::into_raw(Arc::new(WGPURenderBundleEncoderImpl {
        context: context.clone(),
        encoder: Mutex::new(encoder),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateRenderPipeline(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPURenderPipelineDescriptor>,
) -> native::WGPURenderPipeline {
    let device = device.as_ref().expect("invalid device");
    let descriptor = descriptor.expect("invalid descriptor");
    let vertex = wgc::pipeline::VertexState {
        stage: wgc::pipeline::ProgrammableStageDescriptor {
            module: descriptor
                .vertex
                .module
                .as_ref()
                .expect("invalid vertex shader module for vertex state")
                .resource
                .clone(),
            entry_point: string_view_into_label(descriptor.vertex.entryPoint),
            constants: make_slice(descriptor.vertex.constants, descriptor.vertex.constantCount)
                .iter()
                .map(|entry| {
                    (
                        string_view_into_str(entry.key).unwrap_or("").to_string(),
                        entry.value,
                    )
                })
                .collect(),
            // TODO(wgpu.h)
            zero_initialize_workgroup_memory: false,
        },
        buffers: Cow::Owned(
            make_slice(descriptor.vertex.buffers, descriptor.vertex.bufferCount)
                .iter()
                .map(|buffer| {
                    if buffer.stepMode == native::WGPUVertexStepMode_Undefined
                        && buffer.attributeCount == 0
                    {
                        return None;
                    }
                    Some(wgc::pipeline::VertexBufferLayout {
                        array_stride: buffer.arrayStride,
                        step_mode: match buffer.stepMode {
                            native::WGPUVertexStepMode_Undefined if buffer.attributeCount > 0 => {
                                wgt::VertexStepMode::Vertex
                            }
                            native::WGPUVertexStepMode_Vertex => wgt::VertexStepMode::Vertex,
                            native::WGPUVertexStepMode_Instance => wgt::VertexStepMode::Instance,
                            _ => panic!("invalid vertex step mode for vertex buffer layout"),
                        },
                        attributes: Cow::Owned(
                            make_slice(buffer.attributes, buffer.attributeCount)
                                .iter()
                                .map(|attribute| wgt::VertexAttribute {
                                    format: conv::map_vertex_format(attribute.format)
                                        .expect("invalid vertex format for vertex attribute"),
                                    offset: attribute.offset,
                                    shader_location: attribute.shaderLocation,
                                })
                                .collect(),
                        ),
                    })
                })
                .collect(),
        ),
    };
    create_graphics_pipeline(
        device,
        descriptor.label,
        descriptor.layout,
        wgc::pipeline::RenderPipelineVertexProcessor::Vertex(vertex),
        &descriptor.primitive,
        descriptor.depthStencil.as_ref(),
        &descriptor.multisample,
        descriptor.fragment.as_ref(),
    )
}

// The C caller supplies valid pointed-to objects and valid enum values. Check
// nullable arrays, unsupported chains and required stages before conversion.
unsafe fn validate_mesh_pipeline(
    desc: &native::WGPUMeshPipelineDescriptor,
) -> Result<(), &'static str> {
    unsafe fn check_array<'a, T>(data: *const T, count: usize) -> Result<&'a [T], &'static str> {
        if count > isize::MAX as usize / size_of::<T>() || (count != 0 && data.is_null()) {
            return Err("Missing or oversized mesh pipeline descriptor array");
        }
        Ok(make_slice(data, count))
    }
    unsafe fn check_stage(
        module: native::WGPUShaderModule,
        chain: *const native::WGPUChainedStruct,
        data: *const native::WGPUConstantEntry,
        count: usize,
    ) -> Result<(), &'static str> {
        if module.is_null() {
            return Err("Missing shader module in mesh pipeline");
        }
        validate_chain(chain, [])?;
        for entry in check_array(data, count)? {
            validate_chain(entry.nextInChain, [])?;
        }
        Ok(())
    }
    validate_chain(desc.nextInChain, [])?;
    validate_chain(
        desc.primitive.nextInChain,
        [native::WGPUSType_PrimitiveStateExtras],
    )?;
    validate_chain(desc.multisample.nextInChain, [])?;
    if let Some(depth) = desc.depthStencil.as_ref() {
        validate_chain(depth.nextInChain, [])?;
        let format = conv::map_texture_format(depth.format).ok_or("Missing depth format")?;
        if (texture_format_has_depth(format)
            && depth.depthWriteEnabled == native::WGPUOptionalBool_Undefined)
            || (!texture_format_has_depth(format)
                && depth.depthWriteEnabled == native::WGPUOptionalBool_True)
        {
            return Err("Inconsistent depth write setting for mesh pipeline");
        }
    }
    for stage in std::iter::once(&desc.mesh).chain(desc.task.as_ref()) {
        check_stage(
            stage.module,
            stage.nextInChain,
            stage.constants,
            stage.constantCount,
        )?;
    }
    if let Some(fragment) = desc.fragment.as_ref() {
        check_stage(
            fragment.module,
            fragment.nextInChain,
            fragment.constants,
            fragment.constantCount,
        )?;
        for target in check_array(fragment.targets, fragment.targetCount)? {
            validate_chain(target.nextInChain, [])?;
            if from_u64_bits::<wgt::ColorWrites>(target.writeMask).is_none() {
                return Err("Invalid mesh pipeline color write mask");
            }
        }
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateMeshPipeline(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUMeshPipelineDescriptor>,
) -> native::WGPURenderPipeline {
    let device = device.as_ref().expect("invalid device");
    let Some(descriptor) = descriptor else {
        return std::ptr::null();
    };
    let task = descriptor.task.as_ref();
    if let Err(message) = validate_mesh_pipeline(descriptor) {
        device.resource.error_sink().handle_error_nolabel(
            DescriptorError(message.into()),
            "wgpuDeviceCreateMeshPipeline",
        );
        return std::ptr::null();
    }
    let map = |stage: &native::WGPUComputeState| wgc::pipeline::ProgrammableStageDescriptor {
        module: stage.module.as_ref().unwrap().resource.clone(),
        entry_point: string_view_into_label(stage.entryPoint),
        constants: make_slice(stage.constants, stage.constantCount)
            .iter()
            .map(|constant| {
                (
                    string_view_into_str(constant.key).unwrap_or("").to_string(),
                    constant.value,
                )
            })
            .collect(),
        zero_initialize_workgroup_memory: true,
    };
    let task = task.map(|desc| wgc::pipeline::TaskState { stage: map(desc) });
    let mesh = wgc::pipeline::MeshState {
        stage: map(&descriptor.mesh),
    };
    create_graphics_pipeline(
        device,
        descriptor.label,
        descriptor.layout,
        wgc::pipeline::RenderPipelineVertexProcessor::Mesh(task, mesh),
        &descriptor.primitive,
        descriptor.depthStencil.as_ref(),
        &descriptor.multisample,
        descriptor.fragment.as_ref(),
    )
}

// The vertex processor is the only difference between the two pipeline kinds.
#[allow(clippy::too_many_arguments)]
unsafe fn create_graphics_pipeline(
    device: &WGPUDeviceImpl,
    label: native::WGPUStringView,
    layout: native::WGPUPipelineLayout,
    vertex: wgc::pipeline::RenderPipelineVertexProcessor<'_>,
    primitive: &native::WGPUPrimitiveState,
    depth_stencil: Option<&native::WGPUDepthStencilState>,
    multisample: &native::WGPUMultisampleState,
    fragment: Option<&native::WGPUFragmentState>,
) -> native::WGPURenderPipeline {
    let desc = wgc::pipeline::GeneralRenderPipelineDescriptor {
        label: string_view_into_label(label),
        layout: layout.as_ref().map(|v| v.resource.clone()),
        vertex,
        primitive: {
            follow_chain!(map_primitive_state((*primitive), WGPUSType_PrimitiveStateExtras => native::WGPUPrimitiveStateExtras))
        },
        depth_stencil: depth_stencil.map(|desc| {
            let format = conv::map_texture_format(desc.format)
                .expect("invalid texture format for depth stencil state");

            // Validation per spec.
            if texture_format_has_depth(format) {
                if desc.depthWriteEnabled == native::WGPUOptionalBool_Undefined {
                    panic!("Depth write not specified for depth format")
                }
            } else if desc.depthWriteEnabled == native::WGPUOptionalBool_True {
                panic!("Depth write enabled for non-depth format")
            }

            wgt::DepthStencilState {
                format,
                depth_write_enabled: Some(desc.depthWriteEnabled == native::WGPUOptionalBool_True),
                // TODO: Is validation correct if we return always for undefined depth compare?
                depth_compare: Some(
                    conv::map_compare_function(desc.depthCompare)
                        .expect("invalid depth compare function for depth stencil state")
                        .unwrap_or(wgt::CompareFunction::Always),
                ),
                stencil: wgt::StencilState {
                    front: conv::map_stencil_face_state(desc.stencilFront, "front"),
                    back: conv::map_stencil_face_state(desc.stencilBack, "back"),
                    read_mask: desc.stencilReadMask,
                    write_mask: desc.stencilWriteMask,
                },
                bias: wgt::DepthBiasState {
                    constant: desc.depthBias,
                    slope_scale: desc.depthBiasSlopeScale,
                    clamp: desc.depthBiasClamp,
                },
            }
        }),
        multisample: wgt::MultisampleState {
            count: multisample.count,
            mask: multisample.mask as u64,
            alpha_to_coverage_enabled: multisample.alphaToCoverageEnabled != 0,
        },
        fragment: fragment.map(|fragment| wgc::pipeline::FragmentState {
            stage: wgc::pipeline::ProgrammableStageDescriptor {
                module: fragment
                    .module
                    .as_ref()
                    .expect("invalid fragment shader module for render pipeline descriptor")
                    .resource
                    .clone(),
                entry_point: string_view_into_label(fragment.entryPoint),
                constants: make_slice(fragment.constants, fragment.constantCount)
                    .iter()
                    .map(|entry| {
                        (
                            string_view_into_str(entry.key).unwrap_or("").to_string(),
                            entry.value,
                        )
                    })
                    .collect(),
                // TODO(wgpu.h)
                zero_initialize_workgroup_memory: false,
            },
            targets: Cow::Owned(
                make_slice(fragment.targets, fragment.targetCount)
                    .iter()
                    .map(|color_target| {
                        conv::map_texture_format(color_target.format).map(|format| {
                            wgt::ColorTargetState {
                                format,
                                blend: color_target.blend.as_ref().map(|blend| wgt::BlendState {
                                    color: conv::map_blend_component(blend.color),
                                    alpha: conv::map_blend_component(blend.alpha),
                                }),
                                write_mask: from_u64_bits(color_target.writeMask).unwrap(),
                            }
                        })
                    })
                    .collect(),
            ),
        }),
        // TODO(wgpu.h)
        multiview_mask: None,
        // TODO(wgpu.h)
        cache: None,
    };

    let render_pipeline_resource = device.resource.create_render_pipeline(desc);

    Arc::into_raw(Arc::new(WGPURenderPipelineImpl {
        _report: device.context.reports.track(report::Kind::RenderPipeline),
        context: device.context.clone(),
        resource: render_pipeline_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateSampler(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUSamplerDescriptor>,
) -> native::WGPUSampler {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };

    let desc = match descriptor {
        Some(descriptor) => wgc::resource::SamplerDescriptor {
            label: string_view_into_label(descriptor.label),
            address_modes: [
                conv::map_address_mode(descriptor.addressModeU)
                    .unwrap_or(wgt::AddressMode::ClampToEdge),
                conv::map_address_mode(descriptor.addressModeV)
                    .unwrap_or(wgt::AddressMode::ClampToEdge),
                conv::map_address_mode(descriptor.addressModeW)
                    .unwrap_or(wgt::AddressMode::ClampToEdge),
            ],
            mag_filter: conv::map_filter_mode(descriptor.magFilter)
                .unwrap_or(wgt::FilterMode::Nearest),
            min_filter: conv::map_filter_mode(descriptor.minFilter)
                .unwrap_or(wgt::FilterMode::Nearest),
            mipmap_filter: conv::map_mipmap_filter_mode(descriptor.mipmapFilter)
                .unwrap_or(wgt::MipmapFilterMode::Nearest),
            lod_min_clamp: descriptor.lodMinClamp,
            lod_max_clamp: descriptor.lodMaxClamp,
            compare: conv::map_compare_function(descriptor.compare)
                .expect("Invalid compare function"),
            anisotropy_clamp: descriptor.maxAnisotropy,
            border_color: follow_chain!(map_sampler_border_color_extras((*descriptor), WGPUSType_SamplerDescriptorExtras => native::WGPUSamplerDescriptorExtras)),
        },
        // wgpu-core doesn't have Default implementation for SamplerDescriptor,
        // use defaults from spec.
        // ref: https://gpuweb.github.io/gpuweb/#GPUSamplerDescriptor
        None => wgc::resource::SamplerDescriptor {
            label: None,
            address_modes: [
                wgt::AddressMode::ClampToEdge,
                wgt::AddressMode::ClampToEdge,
                wgt::AddressMode::ClampToEdge,
            ],
            mag_filter: wgt::FilterMode::Nearest,
            min_filter: wgt::FilterMode::Nearest,
            mipmap_filter: wgt::MipmapFilterMode::Nearest,
            lod_min_clamp: 0f32,
            lod_max_clamp: 32f32,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        },
    };

    let sampler_resource = device_resource.create_sampler(&desc);

    Arc::into_raw(Arc::new(WGPUSamplerImpl {
        _report: context.reports.track(report::Kind::Sampler),
        resource: sampler_resource,
    }))
}

unsafe fn create_shader_module_impl(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUShaderModuleDescriptor>,
    runtime_checks: wgt::ShaderRuntimeChecks,
) -> native::WGPUShaderModule {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let desc_label = string_view_into_label(descriptor.label);

    let source = follow_chain!(
        map_shader_module((descriptor),
        WGPUSType_ShaderSourceSPIRV => native::WGPUShaderSourceSPIRV,
        WGPUSType_ShaderSourceWGSL => native::WGPUShaderSourceWGSL,
        WGPUSType_ShaderSourceGLSL => native::WGPUShaderSourceGLSL)
    );

    let desc = wgc::pipeline::ShaderModuleDescriptor {
        label: desc_label,
        runtime_checks,
    };

    let shader_module_resource = device_resource.create_shader_module(&desc, source);

    Arc::into_raw(Arc::new(WGPUShaderModuleImpl {
        _report: context.reports.track(report::Kind::ShaderModule),
        resource: shader_module_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateShaderModule(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUShaderModuleDescriptor>,
) -> native::WGPUShaderModule {
    create_shader_module_impl(device, descriptor, wgt::ShaderRuntimeChecks::default())
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateShaderModuleTrusted(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUShaderModuleDescriptor>,
    runtime_checks: native::WGPUShaderRuntimeChecks,
) -> native::WGPUShaderModule {
    create_shader_module_impl(
        device,
        descriptor,
        map_shader_runtime_checks(runtime_checks),
    )
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateTexture(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUTextureDescriptor>,
) -> native::WGPUTexture {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let chain = validate_chain(
        descriptor.nextInChain,
        [native::WGPUSType_TextureBindingViewDimension],
    );
    let desc = wgt::TextureDescriptor {
        texture_binding_view_dimension: chain.ok().and_then(|_| {
            follow_chain!(binding_dimension((descriptor),
            WGPUSType_TextureBindingViewDimension => native::WGPUTextureBindingViewDimension))
        }),
        label: string_view_into_label(descriptor.label),
        size: conv::map_extent3d(&descriptor.size),
        mip_level_count: descriptor.mipLevelCount,
        sample_count: descriptor.sampleCount,
        dimension: conv::map_texture_dimension(descriptor.dimension)
            .unwrap_or(wgt::TextureDimension::D2),
        format: conv::map_texture_format(descriptor.format)
            .expect("invalid texture format for texture descriptor"),
        usage: from_u64_bits(descriptor.usage)
            .expect("invalid texture usage for texture descriptor"),
        view_formats: make_slice(descriptor.viewFormats, descriptor.viewFormatCount)
            .iter()
            .map(|v| {
                conv::map_texture_format(*v).expect("invalid view format for texture descriptor")
            })
            .collect(),
    };

    let texture_resource = match chain {
        Ok(()) => device_resource.create_texture(&desc),
        Err(message) => {
            device_resource
                .error_sink()
                .handle_error_nolabel(DescriptorError(message.into()), "wgpuDeviceCreateTexture");
            resource::Texture::invalid(&device_resource, &desc)
        }
    };

    Arc::into_raw(Arc::new(WGPUTextureImpl {
        _report: context.reports.track(report::Kind::Texture),
        context: context.clone(),
        resource: texture_resource,
        data: TextureData {
            usage: descriptor.usage,
            dimension: descriptor.dimension,
            size: descriptor.size,
            format: descriptor.format,
            mip_level_count: descriptor.mipLevelCount,
            sample_count: descriptor.sampleCount,
        },
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceDestroy(device: native::WGPUDevice) {
    let device_resource = &device.as_ref().expect("invalid device").resource;

    device_resource.destroy();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceGetFeatures(
    device: native::WGPUDevice,
    features: Option<&mut native::WGPUSupportedFeatures>,
) -> native::WGPUStatus {
    let device_resource = &device.as_ref().expect("invalid device").resource;
    let device_features = device_resource.features();
    let features = features.expect("invalid return pointer \"features\"");

    return_features(features, *device_features);

    native::WGPUStatus_Success
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceStartGraphicsDebuggerCapture(
    device: native::WGPUDevice,
) -> native::WGPUBool {
    let device_resource = &device.as_ref().expect("invalid device").resource;

    device_resource.start_graphics_debugger_capture();
    1
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceStopGraphicsDebuggerCapture(device: native::WGPUDevice) {
    let device_resource = &device.as_ref().expect("invalid device").resource;

    device_resource.stop_graphics_debugger_capture()
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSupportedFeaturesFreeMembers(
    supported_features: native::WGPUSupportedFeatures,
) {
    if !supported_features.features.is_null() && supported_features.featureCount > 0 {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            supported_features.features as *mut native::WGPUFeatureName,
            supported_features.featureCount,
        )))
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceGetLimits(
    device: native::WGPUDevice,
    limits: Option<&mut native::WGPULimits>,
) -> native::WGPUBool {
    let device_resource = &device.as_ref().expect("invalid device").resource;
    let limits = limits.expect("invalid return pointer \"limits\"");

    let wgt_limits = device_resource.limits();
    conv::write_limits_struct(wgt_limits.clone(), limits);

    true as native::WGPUBool // indicates that we can fill WGPUChainedStructOut
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceGetQueue(device: native::WGPUDevice) -> native::WGPUQueue {
    let queue = {
        let device = device.as_ref().expect("invalid device");
        &device.queue
    };

    Arc::into_raw(Arc::new(WGPUQueueImpl {
        queue: queue.clone(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceGetNativeMetalDevice(device: native::WGPUDevice) -> *mut c_void {
    #[cfg(all(any(target_os = "ios", target_os = "macos"), feature = "metal"))]
    {
        let device = device.as_ref().expect("invalid device");
        let hal_device = device.resource.clone().as_hal::<hal::api::Metal>();
        if let Some(hal_device) = hal_device {
            return &**hal_device.raw_device() as *const _ as *mut c_void;
        }
        std::ptr::null_mut()
    }
    #[cfg(not(all(any(target_os = "ios", target_os = "macos"), feature = "metal")))]
    {
        let _ = device;
        std::ptr::null_mut()
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceHasFeature(
    device: native::WGPUDevice,
    feature: native::WGPUFeatureName,
) -> native::WGPUBool {
    let device_resource = &device.as_ref().expect("invalid device").resource;
    let device_features = device_resource.features();

    let feature = match conv::map_feature(feature) {
        Some(feature) => feature,
        None => return false as native::WGPUBool,
    };

    device_features.contains(feature) as native::WGPUBool
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDevicePopErrorScope(
    device: native::WGPUDevice,
    callback_info: native::WGPUPopErrorScopeCallbackInfo,
) -> native::WGPUFuture {
    let device = device.as_ref().expect("invalid device");
    let callback = callback_info.callback.expect("invalid callback");
    let (status, error_type, message) = match device.resource.pop_error_scope() {
        Ok(Some(error)) => (
            native::WGPUPopErrorScopeStatus_Success,
            map_error_type(&error),
            error.to_string(),
        ),
        Ok(None) => (
            native::WGPUPopErrorScopeStatus_Success,
            native::WGPUErrorType_NoError,
            String::new(),
        ),
        Err(error) => (
            native::WGPUPopErrorScopeStatus_Error,
            native::WGPUErrorType_NoError,
            error.to_string(),
        ),
    };
    callback(
        status,
        error_type,
        str_into_string_view(&message),
        callback_info.userdata1,
        callback_info.userdata2,
    );

    NULL_FUTURE
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDevicePushErrorScope(
    device: native::WGPUDevice,
    filter: native::WGPUErrorFilter,
) {
    let device = device.as_ref().expect("invalid device");
    let filter = match filter {
        native::WGPUErrorFilter_Validation => wgt::error::ErrorFilter::Validation,
        native::WGPUErrorFilter_OutOfMemory => wgt::error::ErrorFilter::OutOfMemory,
        native::WGPUErrorFilter_Internal => wgt::error::ErrorFilter::Internal,
        _ => panic!("invalid error filter"),
    };
    device.resource.push_error_scope(filter);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceAddRef(device: native::WGPUDevice) {
    assert!(!device.is_null(), "invalid device");
    Arc::increment_strong_count(device);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceRelease(device: native::WGPUDevice) {
    assert!(!device.is_null(), "invalid device");
    Arc::decrement_strong_count(device);
}

// Instance methods

#[no_mangle]
pub unsafe extern "C" fn wgpuInstanceCreateSurface(
    instance: native::WGPUInstance,
    descriptor: Option<&native::WGPUSurfaceDescriptor>,
) -> native::WGPUSurface {
    let context = &instance.as_ref().expect("invalid instance").context;
    let descriptor = descriptor.expect("invalid descriptor");

    let create_surface_params = follow_chain!(
        map_surface((descriptor),
            WGPUSType_SurfaceSourceWindowsHWND => native::WGPUSurfaceSourceWindowsHWND,
            WGPUSType_SurfaceSourceXCBWindow => native::WGPUSurfaceSourceXCBWindow,
            WGPUSType_SurfaceSourceXlibWindow => native::WGPUSurfaceSourceXlibWindow,
            WGPUSType_SurfaceSourceWaylandSurface => native::WGPUSurfaceSourceWaylandSurface,
            WGPUSType_SurfaceSourceMetalLayer => native::WGPUSurfaceSourceMetalLayer,
            WGPUSType_SurfaceSourceAndroidNativeWindow => native::WGPUSurfaceSourceAndroidNativeWindow,
            WGPUSType_SurfaceSourceSwapChainPanel => native::WGPUSurfaceSourceSwapChainPanel,
            WGPUSType_SurfaceSourceOhosNativeWindow => native::WGPUSurfaceSourceOhosNativeWindow)
    );

    let surface_resource = match create_surface_params {
        CreateSurfaceParams::Raw((rdh, rwh)) => {
            match context.instance.create_surface(Some(rdh), rwh) {
                Ok(surface_resource) => surface_resource,
                Err(cause) => {
                    log::error!("wgpuInstanceCreateSurface: {cause}");
                    return std::ptr::null();
                }
            }
        }
        #[cfg(all(any(target_os = "ios", target_os = "macos"), feature = "metal"))]
        CreateSurfaceParams::Metal(layer) => match context.instance.create_surface_metal(layer) {
            Ok(surface_resource) => surface_resource,
            Err(cause) => {
                log::error!("wgpuInstanceCreateSurface: {cause}");
                return std::ptr::null();
            }
        },
        #[cfg(all(target_os = "windows", feature = "dx12"))]
        CreateSurfaceParams::SwapChainPanel(panel) => {
            match context.instance.create_surface_from_swap_chain_panel(panel) {
                Ok(surface_resource) => surface_resource,
                Err(cause) => {
                    log::error!("wgpuInstanceCreateSurface: {cause}");
                    return std::ptr::null();
                }
            }
        }
    };

    Arc::into_raw(Arc::new(WGPUSurfaceImpl {
        _report: context.reports.track(report::Kind::Surface),
        context: context.clone(),
        resource: surface_resource,
        state: Mutex::default(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuInstanceProcessEvents(instance: native::WGPUInstance) {
    let instance = instance.as_ref().expect("invalid instance");
    let context = instance.context.clone();

    match context.instance.poll_all_devices(false) {
        Ok(_queue_empty) => (),
        Err(cause) => {
            log::error!("wgpuInstanceProcessEvents: {cause}");
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuInstanceRequestAdapter(
    instance: native::WGPUInstance,
    options: Option<&native::WGPURequestAdapterOptions>,
    callback_info: native::WGPURequestAdapterCallbackInfo,
) -> native::WGPUFuture {
    let instance = instance.as_ref().expect("invalid instance");
    let context = &instance.context;
    let callback = callback_info.callback.expect("invalid callback");

    let (desc, inputs) = match options {
        Some(options) => (
            wgt::RequestAdapterOptions {
                apply_limit_buckets: false,
                power_preference: match options.powerPreference {
                    native::WGPUPowerPreference_LowPower => wgt::PowerPreference::LowPower,
                    native::WGPUPowerPreference_HighPerformance => {
                        wgt::PowerPreference::HighPerformance
                    }
                    _ => wgt::PowerPreference::default(),
                },
                force_fallback_adapter: options.forceFallbackAdapter != 0,
                compatible_surface: options
                    .compatibleSurface
                    .as_ref()
                    .map(|surface| surface.resource.as_ref()),
            },
            match options.backendType {
                native::WGPUBackendType_Undefined => wgt::Backends::all(),
                native::WGPUBackendType_Null => wgt::Backends::empty(),
                native::WGPUBackendType_WebGPU => wgt::Backends::BROWSER_WEBGPU,
                native::WGPUBackendType_D3D12 => wgt::Backends::DX12,
                native::WGPUBackendType_Metal => wgt::Backends::METAL,
                native::WGPUBackendType_Vulkan => wgt::Backends::VULKAN,
                native::WGPUBackendType_OpenGL => wgt::Backends::GL,
                native::WGPUBackendType_OpenGLES => wgt::Backends::GL,
                native::WGPUBackendType_D3D11 => {
                    callback(
                        native::WGPURequestAdapterStatus_Error,
                        std::ptr::null_mut(),
                        str_into_string_view("unsupported backend type: d3d11"),
                        callback_info.userdata1,
                        callback_info.userdata2,
                    );
                    return NULL_FUTURE;
                }
                backend_type => panic!("invalid backend type: 0x{backend_type:08X}"),
            },
        ),
        None => (wgt::RequestAdapterOptions::default(), wgt::Backends::all()),
    };

    match context.instance.request_adapter(&desc, inputs) {
        Ok(adapter_resource) => {
            callback(
                native::WGPURequestAdapterStatus_Success,
                Arc::into_raw(Arc::new(WGPUAdapterImpl {
                    _report: context.reports.track(report::Kind::Adapter),
                    context: context.clone(),
                    resource: adapter_resource,
                })),
                EMPTY_STRING,
                callback_info.userdata1,
                callback_info.userdata2,
            );
        }
        Err(err) => {
            let message = format_error(&err);
            callback(
                match err {
                    wgt::RequestAdapterError::NotFound {
                        active_backends: _,
                        requested_backends: _,
                        supported_backends: _,
                        no_fallback_backends: _,
                        no_adapter_backends: _,
                        incompatible_surface_backends: _,
                    } => native::WGPURequestAdapterStatus_Unavailable,
                    _ => native::WGPURequestAdapterStatus_Error,
                },
                std::ptr::null_mut(),
                str_into_string_view(&message),
                callback_info.userdata1,
                callback_info.userdata2,
            );
        }
    };

    NULL_FUTURE
}

#[no_mangle]
pub unsafe extern "C" fn wgpuInstanceEnumerateAdapters(
    instance: native::WGPUInstance,
    options: Option<&native::WGPUInstanceEnumerateAdapterOptions>,
    adapters: *mut native::WGPUAdapter,
) -> usize {
    let instance = instance.as_ref().expect("invalid instance");
    let context = &instance.context;

    let inputs = match options {
        Some(options) => {
            map_instance_backend_flags(options.backends as native::WGPUInstanceBackend)
        }
        None => wgt::Backends::all(),
    };

    let result = context.instance.enumerate_adapters(inputs, false);
    let count = result.len();

    if !adapters.is_null() {
        let temp = std::slice::from_raw_parts_mut(adapters, count);

        result.into_iter().enumerate().for_each(|(i, id)| {
            // It's users responsibility to drop the adapters they
            // don't need.

            temp[i] = Arc::into_raw(Arc::new(WGPUAdapterImpl {
                _report: context.reports.track(report::Kind::Adapter),
                context: context.clone(),
                resource: id,
            }));
        });
    }

    count
}

#[no_mangle]
pub unsafe extern "C" fn wgpuInstanceAddRef(instance: native::WGPUInstance) {
    assert!(!instance.is_null(), "invalid instance");
    Arc::increment_strong_count(instance);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuInstanceRelease(instance: native::WGPUInstance) {
    assert!(!instance.is_null(), "invalid instance");
    Arc::decrement_strong_count(instance);
}

// PipelineLayout methods

#[no_mangle]
pub unsafe extern "C" fn wgpuPipelineLayoutAddRef(pipeline_layout: native::WGPUPipelineLayout) {
    assert!(!pipeline_layout.is_null(), "invalid pipeline layout");
    Arc::increment_strong_count(pipeline_layout);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuPipelineLayoutRelease(pipeline_layout: native::WGPUPipelineLayout) {
    assert!(!pipeline_layout.is_null(), "invalid pipeline layout");
    Arc::decrement_strong_count(pipeline_layout);
}

// QuerySet methods

#[no_mangle]
pub unsafe extern "C" fn wgpuQuerySetDestroy(query_set: native::WGPUQuerySet) {
    let query_set_resource = &query_set.as_ref().expect("query set").resource;

    query_set_resource.destroy();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQuerySetGetCount(query_set: native::WGPUQuerySet) -> u32 {
    let query_set = query_set.as_ref().expect("invalid query set");
    query_set.data.query_count
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQuerySetGetType(
    query_set: native::WGPUQuerySet,
) -> native::WGPUQueryType {
    let query_set = query_set.as_ref().expect("invalid query set");
    query_set.data.query_type
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQuerySetAddRef(query_set: native::WGPUQuerySet) {
    assert!(!query_set.is_null(), "invalid query set");
    Arc::increment_strong_count(query_set);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuQuerySetRelease(query_set: native::WGPUQuerySet) {
    assert!(!query_set.is_null(), "invalid query set");
    Arc::decrement_strong_count(query_set);
}

// Queue methods

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueOnSubmittedWorkDone(
    queue: native::WGPUQueue,
    callback_info: native::WGPUQueueWorkDoneCallbackInfo,
) -> native::WGPUFuture {
    let queue_resource = queue
        .as_ref()
        .expect("invalid queue")
        .queue
        .resource
        .clone();
    let callback = callback_info.callback.expect("invalid callback");
    let userdata = new_userdata!(callback_info);

    let closure: wgc::device::queue::SubmittedWorkDoneClosure = Box::new(move || {
        let empty_message = native::WGPUStringView {
            data: std::ptr::null(),
            length: 0,
        };
        callback(
            native::WGPUQueueWorkDoneStatus_Success,
            empty_message,
            userdata.get_1(),
            userdata.get_2(),
        );
    });

    queue_resource.on_submitted_work_done(closure);

    NULL_FUTURE
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueSubmit(
    queue: native::WGPUQueue,
    command_count: usize,
    commands: *const native::WGPUCommandBuffer,
) {
    wgpuQueueSubmitForIndex(queue, command_count, commands);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueGetTimestampPeriod(queue: native::WGPUQueue) -> f32 {
    let queue_resource = queue
        .as_ref()
        .expect("invalid queue")
        .queue
        .resource
        .clone();

    queue_resource.get_timestamp_period()
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueGetNativeMetalCommandQueue(
    queue: native::WGPUQueue,
) -> *mut c_void {
    #[cfg(all(any(target_os = "ios", target_os = "macos"), feature = "metal"))]
    {
        let queue = queue.as_ref().expect("invalid queue");
        // wgpu-hal v29 no longer exposes a public accessor for the raw
        // MTLCommandQueue. Return null until upstream adds one back.
        log::warn!(
            "wgpuQueueGetNativeMetalCommandQueue: not available in current wgpu-hal version"
        );
        let _ = queue;
        std::ptr::null_mut()
    }
    #[cfg(not(all(any(target_os = "ios", target_os = "macos"), feature = "metal")))]
    {
        let _ = queue;
        std::ptr::null_mut()
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueWriteBuffer(
    queue: native::WGPUQueue,
    buffer: native::WGPUBuffer,
    buffer_offset: u64,
    data: *const c_void,
    data_size: usize,
) {
    let queue_resource = queue
        .as_ref()
        .expect("invalid queue")
        .queue
        .resource
        .clone();
    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();

    queue_resource.write_buffer(
        buffer_resource,
        buffer_offset,
        make_slice(data.cast(), data_size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueWriteTexture(
    queue: native::WGPUQueue,
    destination: Option<&native::WGPUTexelCopyTextureInfo>,
    data: *const c_void,
    data_size: usize,
    data_layout: Option<&native::WGPUTexelCopyBufferLayout>,
    write_size: Option<&native::WGPUExtent3D>,
) {
    let queue_resource = queue
        .as_ref()
        .expect("invalid queue")
        .queue
        .resource
        .clone();

    queue_resource.write_texture(
        conv::map_image_copy_texture(destination.expect("invalid destination")),
        make_slice(data.cast(), data_size),
        &conv::map_texture_data_layout(data_layout.expect("invalid data layout")),
        &conv::map_extent3d(write_size.expect("invalid write size")),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueAddRef(queue: native::WGPUQueue) {
    assert!(!queue.is_null(), "invalid queue");
    Arc::increment_strong_count(queue);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuQueueRelease(queue: native::WGPUQueue) {
    assert!(!queue.is_null(), "invalid queue");
    Arc::decrement_strong_count(queue);
}

// RenderBundle methods

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleAddRef(render_bundle: native::WGPURenderBundle) {
    assert!(!render_bundle.is_null(), "invalid render bundle");
    Arc::increment_strong_count(render_bundle);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleRelease(render_bundle: native::WGPURenderBundle) {
    assert!(!render_bundle.is_null(), "invalid render bundle");
    Arc::decrement_strong_count(render_bundle);
}

// RenderBundleEncoder methods

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderDraw(
    bundle: native::WGPURenderBundleEncoder,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let mut encoder = bundle.encoder.lock();

    encoder.draw(vertex_count, instance_count, first_vertex, first_instance);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderDrawIndexed(
    bundle: native::WGPURenderBundleEncoder,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let mut encoder = bundle.encoder.lock();

    encoder.draw_indexed(
        index_count,
        instance_count,
        first_index,
        base_vertex,
        first_instance,
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderDrawIndexedIndirect(
    bundle: native::WGPURenderBundleEncoder,
    indirect_buffer: native::WGPUBuffer,
    indirect_offset: u64,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let indirect_buffer_resource = indirect_buffer
        .as_ref()
        .expect("invalid indirect buffer")
        .resource
        .clone();
    let mut encoder = bundle.encoder.lock();

    encoder.draw_indexed_indirect(indirect_buffer_resource, indirect_offset);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderDrawIndirect(
    bundle: native::WGPURenderBundleEncoder,
    indirect_buffer: native::WGPUBuffer,
    indirect_offset: u64,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let indirect_buffer_resource = indirect_buffer
        .as_ref()
        .expect("invalid indirect buffer")
        .resource
        .clone();
    let mut encoder = bundle.encoder.lock();

    encoder.draw_indirect(indirect_buffer_resource, indirect_offset);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderFinish(
    bundle: native::WGPURenderBundleEncoder,
    descriptor: Option<&native::WGPURenderBundleDescriptor>,
) -> native::WGPURenderBundle {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let context = &bundle.context;
    let mut encoder = bundle.encoder.lock();

    let desc = match descriptor {
        Some(descriptor) => wgt::RenderBundleDescriptor {
            label: string_view_into_label(descriptor.label),
        },
        None => wgt::RenderBundleDescriptor::default(),
    };

    let render_bundle_resource = encoder.finish(&desc);

    Arc::into_raw(Arc::new(WGPURenderBundleImpl {
        _report: context.reports.track(report::Kind::RenderBundle),
        resource: render_bundle_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderInsertDebugMarker(
    bundle: native::WGPURenderBundleEncoder,
    marker_label: native::WGPUStringView,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    bundle
        .encoder
        .lock()
        .insert_debug_marker(string_view_into_str(marker_label).unwrap_or(""));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderPopDebugGroup(
    bundle: native::WGPURenderBundleEncoder,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    bundle.encoder.lock().pop_debug_group();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderPushDebugGroup(
    bundle: native::WGPURenderBundleEncoder,
    group_label: native::WGPUStringView,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    bundle
        .encoder
        .lock()
        .push_debug_group(string_view_into_str(group_label).unwrap_or(""));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderSetBindGroup(
    bundle: native::WGPURenderBundleEncoder,
    group_index: u32,
    group: native::WGPUBindGroup,
    dynamic_offset_count: usize,
    dynamic_offsets: *const u32,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let bind_group_resource = group.as_ref().map(|bg| bg.resource.clone());
    let mut encoder = bundle.encoder.lock();

    encoder.set_bind_group(
        group_index,
        bind_group_resource,
        make_slice(dynamic_offsets, dynamic_offset_count),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderSetIndexBuffer(
    bundle: native::WGPURenderBundleEncoder,
    buffer: native::WGPUBuffer,
    format: native::WGPUIndexFormat,
    offset: u64,
    size: u64,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();
    let mut encoder = bundle.encoder.lock();

    encoder.set_index_buffer(
        buffer_resource,
        conv::map_index_format(format).expect("invalid index format"),
        offset,
        (size != conv::WGPU_WHOLE_SIZE).then_some(size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderSetPipeline(
    bundle: native::WGPURenderBundleEncoder,
    pipeline: native::WGPURenderPipeline,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let pipeline_resource = pipeline
        .as_ref()
        .expect("invalid render pipeline")
        .resource
        .clone();
    let mut encoder = bundle.encoder.lock();

    encoder.set_pipeline(pipeline_resource);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderSetVertexBuffer(
    bundle: native::WGPURenderBundleEncoder,
    slot: u32,
    buffer: native::WGPUBuffer,
    offset: u64,
    size: u64,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let buffer_resource = buffer.as_ref().map(|buffer| buffer.resource.clone());
    let mut encoder = bundle.encoder.lock();

    encoder.set_vertex_buffer(
        slot,
        buffer_resource,
        offset,
        (size != conv::WGPU_WHOLE_SIZE).then_some(size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderAddRef(
    render_bundle_encoder: native::WGPURenderBundleEncoder,
) {
    assert!(
        !render_bundle_encoder.is_null(),
        "invalid render bundle encoder"
    );
    Arc::increment_strong_count(render_bundle_encoder);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderRelease(
    render_bundle_encoder: native::WGPURenderBundleEncoder,
) {
    assert!(
        !render_bundle_encoder.is_null(),
        "invalid render bundle encoder"
    );
    Arc::decrement_strong_count(render_bundle_encoder);
}

// RenderPassEncoder methods

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderBeginOcclusionQuery(
    pass: native::WGPURenderPassEncoder,
    query_index: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.begin_occlusion_query(query_index);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderDrawMeshTasks(
    pass: native::WGPURenderPassEncoder,
    x: u32,
    y: u32,
    z: u32,
) {
    pass.as_ref()
        .expect("invalid render pass")
        .encoder
        .lock()
        .draw_mesh_tasks(x, y, z);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderDrawMeshTasksIndirect(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
) {
    pass.as_ref()
        .expect("invalid render pass")
        .encoder
        .lock()
        .draw_mesh_tasks_indirect(
            buffer.as_ref().expect("invalid buffer").resource.clone(),
            offset,
        );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderMultiDrawMeshTasksIndirect(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    count: u32,
) {
    pass.as_ref()
        .expect("invalid render pass")
        .encoder
        .lock()
        .multi_draw_mesh_tasks_indirect(
            buffer.as_ref().expect("invalid buffer").resource.clone(),
            offset,
            count,
        );
}

// Core 31.0.1 checks the indirect offset and count bounds but does not
// reject an unaligned count word before passing it on to Vulkan.
fn valid_count_offset(
    pass: &WGPURenderPassEncoderImpl,
    offset: u64,
    operation: &'static str,
) -> bool {
    if offset.is_multiple_of(4) {
        return true;
    }
    let device = pass.encoder.lock().device().clone();
    device.error_sink().handle_error_nolabel(
        DescriptorError(format!(
            "Indirect count buffer offset {offset} must be a multiple of 4"
        )),
        operation,
    );
    false
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderMultiDrawMeshTasksIndirectCount(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    count_buffer: native::WGPUBuffer,
    count_offset: u64,
    max_count: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    if !valid_count_offset(
        pass,
        count_offset,
        "wgpuRenderPassEncoderMultiDrawMeshTasksIndirectCount",
    ) {
        return;
    }
    pass.encoder.lock().multi_draw_mesh_tasks_indirect_count(
        buffer.as_ref().expect("invalid buffer").resource.clone(),
        offset,
        count_buffer
            .as_ref()
            .expect("invalid count buffer")
            .resource
            .clone(),
        count_offset,
        max_count,
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderDraw(
    pass: native::WGPURenderPassEncoder,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.draw(vertex_count, instance_count, first_vertex, first_instance);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderDrawIndexed(
    pass: native::WGPURenderPassEncoder,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.draw_indexed(
        index_count,
        instance_count,
        first_index,
        base_vertex,
        first_instance,
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderDrawIndexedIndirect(
    pass: native::WGPURenderPassEncoder,
    indirect_buffer: native::WGPUBuffer,
    indirect_offset: u64,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let indirect_buffer_resource = indirect_buffer
        .as_ref()
        .expect("invalid indirect buffer")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.draw_indexed_indirect(indirect_buffer_resource, indirect_offset);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderDrawIndirect(
    pass: native::WGPURenderPassEncoder,
    indirect_buffer: native::WGPUBuffer,
    indirect_offset: u64,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let indirect_buffer_resource = indirect_buffer
        .as_ref()
        .expect("invalid indirect buffer")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.draw_indirect(indirect_buffer_resource, indirect_offset);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderEnd(pass: native::WGPURenderPassEncoder) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.end();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderEndOcclusionQuery(
    pass: native::WGPURenderPassEncoder,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.end_occlusion_query();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderExecuteBundles(
    pass: native::WGPURenderPassEncoder,
    bundle_count: usize,
    bundles: *const native::WGPURenderBundle,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let bundle_ids = make_slice(bundles, bundle_count)
        .iter()
        .map(|v| v.as_ref().expect("invalid render bundle").resource.clone())
        .collect::<SmallVec<[_; 4]>>();
    let mut encoder = pass.encoder.lock();

    encoder.execute_bundles(&bundle_ids);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderInsertDebugMarker(
    pass: native::WGPURenderPassEncoder,
    marker_label: native::WGPUStringView,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.insert_debug_marker(string_view_into_str(marker_label).unwrap_or(""), 0);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderPopDebugGroup(pass: native::WGPURenderPassEncoder) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.pop_debug_group();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderPushDebugGroup(
    pass: native::WGPURenderPassEncoder,
    group_label: native::WGPUStringView,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.push_debug_group(string_view_into_str(group_label).unwrap_or(""), 0);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetBindGroup(
    pass: native::WGPURenderPassEncoder,
    group_index: u32,
    bind_group: native::WGPUBindGroup,
    dynamic_offset_count: usize,
    dynamic_offsets: *const u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let bind_group_resource = bind_group.as_ref().map(|bg| bg.resource.clone());
    let mut encoder = pass.encoder.lock();

    encoder.set_bind_group(
        group_index,
        bind_group_resource,
        make_slice(dynamic_offsets, dynamic_offset_count),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetBlendConstant(
    pass: native::WGPURenderPassEncoder,
    color: Option<&native::WGPUColor>,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.set_blend_constant(conv::map_color(color.expect("invalid color")));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetIndexBuffer(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    index_format: native::WGPUIndexFormat,
    offset: u64,
    size: u64,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();
    let mut encoder = pass.encoder.lock();

    encoder.set_index_buffer(
        buffer_resource,
        conv::map_index_format(index_format).expect("invalid index format"),
        offset,
        (size != conv::WGPU_WHOLE_SIZE).then_some(size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetPipeline(
    pass: native::WGPURenderPassEncoder,
    render_pipeline: native::WGPURenderPipeline,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let render_pipeline_resource = render_pipeline
        .as_ref()
        .expect("invalid render pipeline")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.set_pipeline(render_pipeline_resource);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetScissorRect(
    pass: native::WGPURenderPassEncoder,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.set_scissor_rect(x, y, width, height);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetStencilReference(
    pass: native::WGPURenderPassEncoder,
    reference: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.set_stencil_reference(reference);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetVertexBuffer(
    pass: native::WGPURenderPassEncoder,
    slot: u32,
    buffer: native::WGPUBuffer,
    offset: u64,
    size: u64,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let buffer_resource = buffer.as_ref().map(|buffer| buffer.resource.clone());
    let mut encoder = pass.encoder.lock();

    encoder.set_vertex_buffer(
        slot,
        buffer_resource,
        offset,
        (size != conv::WGPU_WHOLE_SIZE).then_some(size),
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetViewport(
    pass: native::WGPURenderPassEncoder,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.set_viewport(x, y, width, height, min_depth, max_depth);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderAddRef(
    render_pass_encoder: native::WGPURenderPassEncoder,
) {
    assert!(
        !render_pass_encoder.is_null(),
        "invalid render pass encoder"
    );
    Arc::increment_strong_count(render_pass_encoder);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderRelease(
    render_pass_encoder: native::WGPURenderPassEncoder,
) {
    assert!(
        !render_pass_encoder.is_null(),
        "invalid render pass encoder"
    );
    Arc::decrement_strong_count(render_pass_encoder);
}

// RenderPipeline methods

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPipelineGetBindGroupLayout(
    render_pipeline: native::WGPURenderPipeline,
    group_index: u32,
) -> native::WGPUBindGroupLayout {
    let (render_pipeline_resource, context) = {
        let render_pipeline = render_pipeline.as_ref().expect("invalid render pipeline");
        (render_pipeline.resource.clone(), &render_pipeline.context)
    };
    let bind_group_layout_resource = render_pipeline_resource.get_bind_group_layout(group_index);

    Arc::into_raw(Arc::new(WGPUBindGroupLayoutImpl {
        _report: context.reports.track(report::Kind::BindGroupLayout),
        resource: bind_group_layout_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPipelineAddRef(render_pipeline: native::WGPURenderPipeline) {
    assert!(!render_pipeline.is_null(), "invalid render pipeline");
    Arc::increment_strong_count(render_pipeline);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPipelineRelease(render_pipeline: native::WGPURenderPipeline) {
    assert!(!render_pipeline.is_null(), "invalid render pipeline");
    Arc::decrement_strong_count(render_pipeline);
}

// Sampler methods

#[no_mangle]
pub unsafe extern "C" fn wgpuSamplerAddRef(sampler: native::WGPUSampler) {
    assert!(!sampler.is_null(), "invalid sampler");
    Arc::increment_strong_count(sampler);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuSamplerRelease(sampler: native::WGPUSampler) {
    assert!(!sampler.is_null(), "invalid sampler");
    Arc::decrement_strong_count(sampler);
}

// ShaderModule methods

#[no_mangle]
pub unsafe extern "C" fn wgpuShaderModuleAddRef(shader_module: native::WGPUShaderModule) {
    assert!(!shader_module.is_null(), "invalid shader module");
    Arc::increment_strong_count(shader_module);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuShaderModuleRelease(shader_module: native::WGPUShaderModule) {
    assert!(!shader_module.is_null(), "invalid shader module");
    Arc::decrement_strong_count(shader_module);
}

// Surface methods

// The caller owns a valid C reference on entry. Retain the wrapper, including
// the frame state, while core can dispatch callbacks releasing that reference.
unsafe fn retain_surface(surface: native::WGPUSurface) -> Arc<WGPUSurfaceImpl> {
    wgpuSurfaceAddRef(surface);
    Arc::from_raw(surface)
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceConfigure(
    surface: native::WGPUSurface,
    config: Option<&native::WGPUSurfaceConfiguration>,
) {
    let surface = retain_surface(surface);
    let Some(config) = config else {
        wgpuSurfaceUnconfigure(Arc::as_ptr(&surface));
        log::warn!("Missing surface configuration");
        return;
    };
    let device = config.device.as_ref().map(|d| d.resource.clone());
    let surface_config = validate_chain(
        config.nextInChain,
        [native::WGPUSType_SurfaceConfigurationExtras],
    )
    .and_then(|_| {
        follow_chain!(map_surface_configuration(
            (config),
            WGPUSType_SurfaceConfigurationExtras => native::WGPUSurfaceConfigurationExtras
        ))
    });
    let texture = TextureData {
        usage: config.usage,
        dimension: native::WGPUTextureDimension_2D,
        format: config.format,
        mip_level_count: 1,
        size: native::WGPUExtent3D {
            width: config.width,
            height: config.height,
            depthOrArrayLayers: 1,
        },
        sample_count: 1,
    };
    {
        let mut state = surface.state.lock();
        if matches!(*state, SurfaceState::Transitioning) {
            log::warn!("surface operation already in progress");
            return;
        }
        *state = SurfaceState::Transitioning;
    }

    // Core may dispatch user callbacks during configure. Do not retain our
    // state lock across any operation that can call back into the C API.
    surface.resource.unconfigure();
    let Some(device) = device.filter(|d| d.is_valid()) else {
        *surface.state.lock() = SurfaceState::Unconfigured;
        log::warn!("Missing or lost surface device");
        return;
    };
    let surface_config = match surface_config {
        Ok(config) => config,
        Err(message) => {
            *surface.state.lock() = SurfaceState::Unconfigured;
            device
                .error_sink()
                .handle_error_nolabel(DescriptorError(message.into()), "wgpuSurfaceConfigure");
            return;
        }
    };
    match surface.resource.configure(&device, &surface_config) {
        Ok(()) => *surface.state.lock() = SurfaceState::Ready(texture),
        Err(cause) => {
            *surface.state.lock() = SurfaceState::Unconfigured;
            device
                .error_sink()
                .handle_error_nolabel(cause, "wgpuSurfaceConfigure");
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceGetCapabilities(
    surface: native::WGPUSurface,
    adapter: native::WGPUAdapter,
    capabilities: Option<&mut native::WGPUSurfaceCapabilities>,
) -> native::WGPUStatus {
    let adapter_resource = &adapter.as_ref().expect("invalid adapter").resource;
    let surface_resource = surface.as_ref().expect("invalid surface").resource.clone();
    let capabilities = capabilities.expect("invalid return pointer \"capabilities\"");

    let caps = match surface_resource.get_capabilities(adapter_resource) {
        Ok(caps) => caps,
        Err(
            wgc::instance::GetSurfaceSupportError::FailedToRetrieveSurfaceCapabilitiesForAdapter,
        ) => wgt::SurfaceCapabilities::default(),
        Err(cause) => {
            log::warn!("Surface Capabilities error: {}", cause);
            return native::WGPUStatus_Error;
        }
    };

    capabilities.usages =
        conv::to_native_texture_usage_flags(caps.usages) as native::WGPUTextureUsage;

    let formats = caps
        .formats
        .iter()
        // some texture formats are not in webgpu.h and
        // conv::to_native_texture_format returns None for them.
        // so, filter them out.
        .filter_map(|f| conv::to_native_texture_format(*f))
        .collect::<Vec<_>>();

    if !formats.is_empty() {
        let mut array = formats.into_boxed_slice();
        capabilities.formats = array.as_mut_ptr();
        capabilities.formatCount = array.len();
        mem::forget(array);
    } else {
        capabilities.formats = std::ptr::null_mut();
        capabilities.formatCount = 0;
    }

    let present_modes = caps
        .present_modes
        .iter()
        .filter_map(|f| conv::to_native_present_mode(*f))
        .collect::<Vec<_>>();

    if !present_modes.is_empty() {
        let mut array = present_modes.into_boxed_slice();
        capabilities.presentModes = array.as_mut_ptr();
        capabilities.presentModeCount = array.len();
        mem::forget(array);
    } else {
        capabilities.presentModes = std::ptr::null_mut();
        capabilities.presentModeCount = 0;
    }

    let alpha_modes = caps
        .alpha_modes
        .iter()
        .map(|f| conv::to_native_composite_alpha_mode(*f))
        .collect::<Vec<_>>();

    if !alpha_modes.is_empty() {
        let mut array = alpha_modes.into_boxed_slice();
        capabilities.alphaModes = array.as_mut_ptr();
        capabilities.alphaModeCount = array.len();
        mem::forget(array);
    } else {
        capabilities.alphaModes = std::ptr::null_mut();
        capabilities.alphaModeCount = 0;
    }

    native::WGPUStatus_Success
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceGetCurrentTexture(
    surface: native::WGPUSurface,
    surface_texture: Option<&mut native::WGPUSurfaceTexture>,
) {
    let surface = retain_surface(surface);
    let context = &surface.context;
    let surface_texture = surface_texture.expect("invalid return pointer \"surface_texture\"");

    surface_texture.texture = std::ptr::null_mut();
    surface_texture.status = native::WGPUSurfaceGetCurrentTextureStatus_Error;
    let texture_data = {
        let mut state = surface.state.lock();
        let SurfaceState::Ready(texture_data) = *state else {
            return;
        };
        *state = SurfaceState::Transitioning;
        texture_data
    };

    match surface.resource.get_current_texture() {
        Ok(wgc::present::SurfaceOutput { status, texture }) => {
            surface_texture.status = match status {
                wgt::SurfaceStatus::Good => {
                    native::WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal
                }
                wgt::SurfaceStatus::Suboptimal => {
                    native::WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal
                }
                wgt::SurfaceStatus::Timeout => native::WGPUSurfaceGetCurrentTextureStatus_Timeout,
                wgt::SurfaceStatus::Outdated => native::WGPUSurfaceGetCurrentTextureStatus_Outdated,
                wgt::SurfaceStatus::Lost => native::WGPUSurfaceGetCurrentTextureStatus_Lost,
                wgt::SurfaceStatus::Occluded => native::WGPUSurfaceGetCurrentTextureStatus_Occluded,
                wgt::SurfaceStatus::Validation => native::WGPUSurfaceGetCurrentTextureStatus_Error,
            };
            if let Some(texture_resource) = texture {
                surface_texture.texture = Arc::into_raw(Arc::new(WGPUTextureImpl {
                    _report: context.reports.track(report::Kind::Texture),
                    context: context.clone(),
                    resource: texture_resource,
                    data: texture_data,
                }));
                *surface.state.lock() = SurfaceState::Acquired(texture_data);
            } else {
                *surface.state.lock() = SurfaceState::Ready(texture_data);
            }
        }
        Err(cause) => {
            *surface.state.lock() = SurfaceState::Ready(texture_data);
            log::warn!("Surface acquisition error: {cause}");
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfacePresent(surface: native::WGPUSurface) -> native::WGPUStatus {
    let surface = retain_surface(surface);
    let texture_data = {
        let mut state = surface.state.lock();
        let SurfaceState::Acquired(texture_data) = *state else {
            return native::WGPUStatus_Error;
        };
        *state = SurfaceState::Transitioning;
        texture_data
    };
    let result = surface.resource.present();
    *surface.state.lock() = SurfaceState::Ready(texture_data);
    match result {
        Ok(wgt::SurfaceStatus::Good | wgt::SurfaceStatus::Suboptimal) => native::WGPUStatus_Success,
        Ok(status) => {
            log::warn!("Surface presentation failed: {status:?}");
            native::WGPUStatus_Error
        }
        Err(cause) => {
            log::warn!("Presentation error: {cause}");
            native::WGPUStatus_Error
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceUnconfigure(surface: native::WGPUSurface) {
    let surface = retain_surface(surface);
    {
        let mut state = surface.state.lock();
        if matches!(
            *state,
            SurfaceState::Transitioning | SurfaceState::Unconfigured
        ) {
            return;
        }
        *state = SurfaceState::Transitioning;
    }
    surface.resource.unconfigure();
    *surface.state.lock() = SurfaceState::Unconfigured;
}

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceAddRef(surface: native::WGPUSurface) {
    assert!(!surface.is_null(), "invalid surface");
    Arc::increment_strong_count(surface);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceRelease(surface: native::WGPUSurface) {
    assert!(!surface.is_null(), "invalid surface");
    Arc::decrement_strong_count(surface);
}

// SurfaceCapabilities methods

#[no_mangle]
pub unsafe extern "C" fn wgpuSurfaceCapabilitiesFreeMembers(
    capabilities: native::WGPUSurfaceCapabilities,
) {
    if !capabilities.formats.is_null() && capabilities.formatCount > 0 {
        drop(Vec::from_raw_parts(
            capabilities.formats as *mut native::WGPUTextureFormat,
            capabilities.formatCount,
            capabilities.formatCount,
        ));
    }
    if !capabilities.presentModes.is_null() && capabilities.presentModeCount > 0 {
        drop(Vec::from_raw_parts(
            capabilities.presentModes as *mut native::WGPUPresentMode,
            capabilities.presentModeCount,
            capabilities.presentModeCount,
        ));
    }
    if !capabilities.alphaModes.is_null() && capabilities.alphaModeCount > 0 {
        drop(Vec::from_raw_parts(
            capabilities.alphaModes as *mut native::WGPUCompositeAlphaMode,
            capabilities.alphaModeCount,
            capabilities.alphaModeCount,
        ));
    }
}

fn binding_dimension(
    _: &native::WGPUTextureDescriptor,
    ext: Option<&native::WGPUTextureBindingViewDimension>,
) -> Option<wgt::TextureViewDimension> {
    ext.and_then(|ext| conv::map_texture_view_dimension(ext.textureBindingViewDimension))
}

fn texture_swizzle(
    _: &native::WGPUTextureViewDescriptor,
    ext: Option<&native::WGPUTextureComponentSwizzleDescriptor>,
) -> wgt::TextureComponentSwizzle {
    use wgt::ComponentSwizzle as C;
    let Some(ext) = ext else {
        return Default::default();
    };
    let component = |value, identity| match value {
        native::WGPUComponentSwizzle_Zero => C::Zero,
        native::WGPUComponentSwizzle_One => C::One,
        native::WGPUComponentSwizzle_R => C::R,
        native::WGPUComponentSwizzle_G => C::G,
        native::WGPUComponentSwizzle_B => C::B,
        native::WGPUComponentSwizzle_A => C::A,
        _ => identity,
    };
    wgt::TextureComponentSwizzle {
        r: component(ext.swizzle.r, C::R),
        g: component(ext.swizzle.g, C::G),
        b: component(ext.swizzle.b, C::B),
        a: component(ext.swizzle.a, C::A),
    }
}

// Texture methods

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureCreateView(
    texture: native::WGPUTexture,
    descriptor: Option<&native::WGPUTextureViewDescriptor>,
) -> native::WGPUTextureView {
    let (texture_resource, context) = {
        let texture = texture.as_ref().expect("invalid texture");
        (texture.resource.clone(), &texture.context)
    };

    let desc = match descriptor {
        Some(descriptor)
            if validate_chain(
                descriptor.nextInChain,
                [native::WGPUSType_TextureComponentSwizzleDescriptor],
            )
            .is_err() =>
        {
            // Core owns invalid views. Request an empty subresource range to
            // obtain its normal error object and exactly one validation event.
            log::warn!("Invalid texture view extension chain");
            resource::TextureViewDescriptor {
                label: string_view_into_label(descriptor.label),
                range: wgt::ImageSubresourceRange {
                    mip_level_count: Some(0),
                    ..Default::default()
                },
                ..Default::default()
            }
        }
        Some(descriptor) => wgc::resource::TextureViewDescriptor {
            swizzle: follow_chain!(texture_swizzle((descriptor),
                WGPUSType_TextureComponentSwizzleDescriptor => native::WGPUTextureComponentSwizzleDescriptor)),
            usage: Some(conv::map_texture_usage_flags(descriptor.usage)),
            label: string_view_into_label(descriptor.label),
            format: conv::map_texture_format(descriptor.format),
            dimension: conv::map_texture_view_dimension(descriptor.dimension),
            range: wgt::ImageSubresourceRange {
                aspect: conv::map_texture_aspect(descriptor.aspect)
                    .unwrap_or(wgt::TextureAspect::All),
                base_mip_level: descriptor.baseMipLevel,
                mip_level_count: match descriptor.mipLevelCount {
                    native::WGPU_MIP_LEVEL_COUNT_UNDEFINED => None,
                    _ => Some(descriptor.mipLevelCount),
                },
                base_array_layer: descriptor.baseArrayLayer,
                array_layer_count: match descriptor.arrayLayerCount {
                    native::WGPU_ARRAY_LAYER_COUNT_UNDEFINED => None,
                    _ => Some(descriptor.arrayLayerCount),
                },
            },
        },
        None => wgc::resource::TextureViewDescriptor::default(),
    };

    let texture_view_resource = texture_resource.create_view(&desc);

    Arc::into_raw(Arc::new(WGPUTextureViewImpl {
        _report: context.reports.track(report::Kind::TextureView),
        resource: texture_view_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureDestroy(texture: native::WGPUTexture) {
    let texture_resource = &texture.as_ref().expect("invalid texture").resource;

    // Per spec, no error to report. Even calling destroy multiple times is valid.
    texture_resource.destroy();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetDepthOrArrayLayers(texture: native::WGPUTexture) -> u32 {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.size.depthOrArrayLayers
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetDimension(
    texture: native::WGPUTexture,
) -> native::WGPUTextureDimension {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.dimension
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetFormat(
    texture: native::WGPUTexture,
) -> native::WGPUTextureFormat {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.format
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetHeight(texture: native::WGPUTexture) -> u32 {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.size.height
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetMipLevelCount(texture: native::WGPUTexture) -> u32 {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.mip_level_count
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetSampleCount(texture: native::WGPUTexture) -> u32 {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.sample_count
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetUsage(
    texture: native::WGPUTexture,
) -> native::WGPUTextureUsage {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.usage
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetWidth(texture: native::WGPUTexture) -> u32 {
    let texture = texture.as_ref().expect("invalid texture");
    texture.data.size.width
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureGetNativeMetalTexture(
    texture: native::WGPUTexture,
) -> *mut c_void {
    #[cfg(all(any(target_os = "ios", target_os = "macos"), feature = "metal"))]
    {
        let texture = texture.as_ref().expect("invalid texture");
        let hal_texture = texture.resource.clone().as_hal::<hal::api::Metal>();
        if let Some(hal_texture) = hal_texture {
            return hal_texture.raw_handle() as *const _ as *mut c_void;
        }
        std::ptr::null_mut()
    }
    #[cfg(not(all(any(target_os = "ios", target_os = "macos"), feature = "metal")))]
    {
        let _ = texture;
        std::ptr::null_mut()
    }
}

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureAddRef(texture: native::WGPUTexture) {
    assert!(!texture.is_null(), "invalid texture");
    Arc::increment_strong_count(texture);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuTextureRelease(texture: native::WGPUTexture) {
    assert!(!texture.is_null(), "invalid texture");
    Arc::decrement_strong_count(texture);
}

// TextureView methods

#[no_mangle]
pub unsafe extern "C" fn wgpuTextureViewAddRef(texture_view: native::WGPUTextureView) {
    assert!(!texture_view.is_null(), "invalid texture");
    Arc::increment_strong_count(texture_view);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuTextureViewRelease(texture_view: native::WGPUTextureView) {
    assert!(!texture_view.is_null(), "invalid texture");
    Arc::decrement_strong_count(texture_view);
}

// wgpu.h functions

#[no_mangle]
pub unsafe extern "C" fn wgpuGenerateReport(
    instance: native::WGPUInstance,
    native_report: Option<&mut native::WGPUGlobalReport>,
) {
    let context = &instance.as_ref().expect("invalid instance").context;
    let native_report = native_report.expect("invalid return pointer \"native_report\"");
    *native_report = context.reports.snapshot();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuQueueSubmitForIndex(
    queue: native::WGPUQueue,
    command_count: usize,
    commands: *const native::WGPUCommandBuffer,
) -> native::WGPUSubmissionIndex {
    let queue_resource = queue
        .as_ref()
        .expect("invalid queue")
        .queue
        .resource
        .clone();

    let command_buffers = make_slice(commands, command_count)
        .iter()
        .map(|command_buffer| {
            let command_buffer = command_buffer.as_ref().expect("invalid command buffer");
            command_buffer.resource.clone()
        })
        .collect::<SmallVec<[_; 4]>>();

    queue_resource.submit(&command_buffers).unwrap_or(0)
}

// FIXME: rework this function to match how wgpu v27 handles polling devices
#[no_mangle]
pub unsafe extern "C" fn wgpuDevicePoll(
    device: native::WGPUDevice,
    wait: native::WGPUBool,
    submission_index: Option<&native::WGPUSubmissionIndex>,
) -> native::WGPUBool {
    let device_resource = device.as_ref().expect("invalid device").resource.clone();

    let maintain = match wait != 0 {
        true => match submission_index {
            Some(&index) => wgt::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            },
            None => wgt::PollType::wait_indefinitely(),
        },
        false => wgt::PollType::Poll,
    };

    match device_resource.poll(maintain) {
        Ok(wgt::PollStatus::QueueEmpty) => 1,
        Ok(_) => 0,
        Err(cause) => {
            log::error!("wgpuDevicePoll: {cause}");
            0
        }
    }
}

// FIXME: wgpu has generic shader passthrough now, we should be doing something similar
#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateShaderModuleSpirV(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUShaderModuleDescriptorSpirV>,
) -> native::WGPUShaderModule {
    let (device_resource, context) = {
        let device = device.as_ref().expect("invalid device");
        (device.resource.clone(), &device.context)
    };
    let descriptor = descriptor.expect("invalid descriptor");

    let source = Cow::Borrowed(make_slice(
        descriptor.source,
        descriptor.sourceSize as usize,
    ));

    let desc_label = string_view_into_label(descriptor.label);

    let desc = wgc::pipeline::ShaderModuleDescriptorPassthrough {
        label: desc_label.to_owned(),
        spirv: Some(source),
        ..Default::default()
    };

    let shader_module_resource = device_resource.create_shader_module_passthrough(&desc);

    Arc::into_raw(Arc::new(WGPUShaderModuleImpl {
        _report: context.reports.track(report::Kind::ShaderModule),
        resource: shader_module_resource,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderSetImmediates(
    pass: native::WGPURenderPassEncoder,
    offset: u32,
    data: *const u8,
    size: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.set_immediates(offset, make_slice(data, size as usize));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderSetImmediates(
    pass: native::WGPUComputePassEncoder,
    offset: u32,
    data: *const u8,
    size: u32,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.set_immediates(offset, make_slice(data, size as usize));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderBundleEncoderSetImmediates(
    bundle: native::WGPURenderBundleEncoder,
    offset: u32,
    data: *const u8,
    size: u32,
) {
    let bundle = bundle.as_ref().expect("invalid render bundle");
    let mut encoder = bundle.encoder.lock();

    encoder.set_immediates(offset, make_slice(data, size as usize));
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderMultiDrawIndirect(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    count: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();
    let mut encoder = pass.encoder.lock();

    encoder.multi_draw_indirect(buffer_resource, offset, count);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderMultiDrawIndexedIndirect(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    count: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();
    let mut encoder = pass.encoder.lock();

    encoder.multi_draw_indexed_indirect(buffer_resource, offset, count);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderMultiDrawIndirectCount(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    count_buffer: native::WGPUBuffer,
    count_buffer_offset: u64,
    max_count: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    if !valid_count_offset(
        pass,
        count_buffer_offset,
        "wgpuRenderPassEncoderMultiDrawIndirectCount",
    ) {
        return;
    }

    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();
    let count_buffer_resource = count_buffer
        .as_ref()
        .expect("invalid count buffer")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.multi_draw_indirect_count(
        buffer_resource,
        offset,
        count_buffer_resource,
        count_buffer_offset,
        max_count,
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderMultiDrawIndexedIndirectCount(
    pass: native::WGPURenderPassEncoder,
    buffer: native::WGPUBuffer,
    offset: u64,
    count_buffer: native::WGPUBuffer,
    count_buffer_offset: u64,
    max_count: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    if !valid_count_offset(
        pass,
        count_buffer_offset,
        "wgpuRenderPassEncoderMultiDrawIndexedIndirectCount",
    ) {
        return;
    }

    let buffer_resource = buffer.as_ref().expect("invalid buffer").resource.clone();
    let count_buffer_resource = count_buffer
        .as_ref()
        .expect("invalid count buffer")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.multi_draw_indexed_indirect_count(
        buffer_resource,
        offset,
        count_buffer_resource,
        count_buffer_offset,
        max_count,
    );
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderBeginPipelineStatisticsQuery(
    pass: native::WGPUComputePassEncoder,
    query_set: native::WGPUQuerySet,
    query_index: u32,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let query_set_resource = query_set
        .as_ref()
        .expect("invalid query set")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.begin_pipeline_statistics_query(query_set_resource, query_index);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderEndPipelineStatisticsQuery(
    pass: native::WGPUComputePassEncoder,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let mut encoder = pass.encoder.lock();

    encoder.end_pipeline_statistics_query();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderBeginPipelineStatisticsQuery(
    pass: native::WGPURenderPassEncoder,
    query_set: native::WGPUQuerySet,
    query_index: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let query_set_resource = query_set
        .as_ref()
        .expect("invalid query set")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.begin_pipeline_statistics_query(query_set_resource, query_index);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderEndPipelineStatisticsQuery(
    pass: native::WGPURenderPassEncoder,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let mut encoder = pass.encoder.lock();

    encoder.end_pipeline_statistics_query();
}

#[no_mangle]
pub unsafe extern "C" fn wgpuComputePassEncoderWriteTimestamp(
    pass: native::WGPUComputePassEncoder,
    query_set: native::WGPUQuerySet,
    query_index: u32,
) {
    let pass = pass.as_ref().expect("invalid compute pass");
    let query_set_resource = query_set
        .as_ref()
        .expect("invalid query set")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.write_timestamp(query_set_resource, query_index);
}

#[no_mangle]
pub unsafe extern "C" fn wgpuRenderPassEncoderWriteTimestamp(
    pass: native::WGPURenderPassEncoder,
    query_set: native::WGPUQuerySet,
    query_index: u32,
) {
    let pass = pass.as_ref().expect("invalid render pass");
    let query_set_resource = query_set
        .as_ref()
        .expect("invalid query set")
        .resource
        .clone();
    let mut encoder = pass.encoder.lock();

    encoder.write_timestamp(query_set_resource, query_index);
}
