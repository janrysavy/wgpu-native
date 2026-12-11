#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "wgpu.h"
#include <stdio.h>
#include <string.h>

#define REQUIRE(test) do { if (!(test)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test); return 1; } } while (0)

static void adapter_ready(WGPURequestAdapterStatus status, WGPUAdapter adapter,
                          WGPUStringView message, void *result, void *unused) {
    if (status == WGPURequestAdapterStatus_Success)
        *(WGPUAdapter *)result = adapter;
}

static void device_ready(WGPURequestDeviceStatus status, WGPUDevice device,
                         WGPUStringView message, void *result, void *unused) {
    if (status == WGPURequestDeviceStatus_Success)
        *(WGPUDevice *)result = device;
}

static void map_ready(WGPUMapAsyncStatus status, WGPUStringView message,
                      void *result, void *unused) {
    *(WGPUMapAsyncStatus *)result = status;
}

static int lost_count, failed_count, failed_request;
static WGPUPopErrorScopeStatus pop_status;
static WGPUErrorType pop_type;
static int pop_count;

static void lost(WGPUDevice const *device, WGPUDeviceLostReason reason,
                 WGPUStringView message, void *u1, void *u2) {
    if (device && !*device) {
        lost_count += reason == WGPUDeviceLostReason_Destroyed;
        failed_count += reason == WGPUDeviceLostReason_FailedCreation;
    }
}

static void rejected(WGPURequestDeviceStatus status, WGPUDevice device,
                     WGPUStringView message, void *u1, void *u2) {
    if (status == WGPURequestDeviceStatus_Error && !device && message.length)
        failed_request++;
}

static void popped(WGPUPopErrorScopeStatus status, WGPUErrorType type,
                   WGPUStringView message, void *u1, void *u2) {
    pop_status = status;
    pop_type = type;
    pop_count++;
}

static int test_surface(WGPUInstance instance, WGPUDevice device) {
    HWND window = CreateWindowA("STATIC", "test", WS_OVERLAPPEDWINDOW,
                               0, 0, 96, 96, NULL, NULL, GetModuleHandle(NULL), NULL);
    REQUIRE(window);
    WGPUSurfaceSourceWindowsHWND source = WGPU_SURFACE_SOURCE_WINDOWS_HWND_INIT;
    source.hinstance = GetModuleHandle(NULL);
    source.hwnd = window;
    WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
    desc.nextInChain = &source.chain;
    WGPUSurface surface = wgpuInstanceCreateSurface(instance, &desc);
    REQUIRE(surface);
    WGPUSurfaceConfiguration config = WGPU_SURFACE_CONFIGURATION_INIT;
    config.device = device;
    config.format = WGPUTextureFormat_BGRA8Unorm;
    config.width = config.height = 64;
    config.presentMode = WGPUPresentMode_Fifo;
    WGPUSurfaceTexture first = WGPU_SURFACE_TEXTURE_INIT;
    WGPUSurfaceTexture second = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceConfigure(surface, &config);
    wgpuSurfaceGetCurrentTexture(surface, &first);
    REQUIRE(first.texture);
    wgpuSurfaceGetCurrentTexture(surface, &second);
    REQUIRE(!second.texture && second.status == WGPUSurfaceGetCurrentTextureStatus_Error);
    REQUIRE(wgpuSurfacePresent(surface) == WGPUStatus_Success);
    wgpuSurfaceGetCurrentTexture(surface, &second);
    REQUIRE(second.texture);
    wgpuTextureRelease(first.texture);
    REQUIRE(wgpuSurfacePresent(surface) == WGPUStatus_Success);
    wgpuTextureRelease(second.texture);
    REQUIRE(wgpuSurfacePresent(surface) == WGPUStatus_Error);
    WGPUSurfaceConfiguration invalid = WGPU_SURFACE_CONFIGURATION_INIT;
    wgpuSurfaceConfigure(surface, &invalid);
    wgpuSurfaceGetCurrentTexture(surface, &second);
    REQUIRE(!second.texture && second.status == WGPUSurfaceGetCurrentTextureStatus_Error);
    wgpuSurfaceConfigure(surface, &config);
    wgpuSurfaceUnconfigure(surface);
    wgpuSurfaceGetCurrentTexture(surface, &second);
    REQUIRE(!second.texture && second.status == WGPUSurfaceGetCurrentTextureStatus_Error);
    wgpuSurfaceRelease(surface);
    DestroyWindow(window);
    return 0;
}

typedef struct MapPair {
    WGPUBuffer buffers[2];
    WGPUMapAsyncStatus result[2];
    int calls;
} MapPair;

static void cancel_peer(WGPUMapAsyncStatus status, WGPUStringView message,
                        void *user, void *peer) {
    MapPair *pair = (MapPair *)user;
    if (pair->calls < 2)
        pair->result[pair->calls] = status;
    if (++pair->calls == 1)
        wgpuBufferUnmap((WGPUBuffer)peer);
}

static int test_cancellation(WGPUDevice device) {
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.size = 16;
    desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    MapPair pair = {0};
    for (int i = 0; i < 2; ++i)
        pair.buffers[i] = wgpuDeviceCreateBuffer(device, &desc);
    for (int i = 0; i < 2; ++i) {
        WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        info.mode = WGPUCallbackMode_AllowProcessEvents;
        info.callback = cancel_peer;
        info.userdata1 = &pair;
        info.userdata2 = pair.buffers[1 - i];
        wgpuBufferMapAsync(pair.buffers[i], WGPUMapMode_Read, 0, 16, info);
    }
    wgpuDevicePoll(device, 1, NULL);
    REQUIRE(pair.calls == 2);
    REQUIRE(pair.result[0] == WGPUMapAsyncStatus_Success);
    REQUIRE(pair.result[1] == WGPUMapAsyncStatus_Aborted);
    REQUIRE(wgpuBufferGetMapState(pair.buffers[0]) != wgpuBufferGetMapState(pair.buffers[1]));
    for (int i = 0; i < 2; ++i) {
        wgpuBufferUnmap(pair.buffers[i]);
        wgpuBufferRelease(pair.buffers[i]);
    }
    return 0;
}

typedef struct Cancellation {
    WGPUBuffer own;
    WGPUBuffer other;
    HANDLE ready;
    HANDLE peer_ready;
    int passed;
} Cancellation;

static void cross_cancel(WGPUMapAsyncStatus status, WGPUStringView message,
                         void *user, void *unused) {
    Cancellation *item = (Cancellation *)user;
    if (status != WGPUMapAsyncStatus_Aborted || !SetEvent(item->ready) ||
        WaitForSingleObject(item->peer_ready, 5000) != WAIT_OBJECT_0)
        return;
    wgpuBufferUnmap(item->other);
    item->passed++;
}

static DWORD WINAPI cancel_thread(void *user) {
    Cancellation *item = (Cancellation *)user;
    wgpuBufferUnmap(item->own);
    return 0;
}

static int test_cross_cancel(WGPUDevice device) {
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.size = 16;
    desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    Cancellation items[2] = {0};
    HANDLE threads[2];
    for (int i = 0; i < 2; ++i) {
        items[i].own = wgpuDeviceCreateBuffer(device, &desc);
        items[i].ready = CreateEvent(NULL, TRUE, FALSE, NULL);
        REQUIRE(items[i].own && items[i].ready);
    }
    for (int i = 0; i < 2; ++i) {
        items[i].other = items[1-i].own;
        items[i].peer_ready = items[1-i].ready;
        WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        info.mode = WGPUCallbackMode_AllowProcessEvents;
        info.callback = cross_cancel;
        info.userdata1 = &items[i];
        wgpuBufferMapAsync(items[i].own, WGPUMapMode_Read, 0, 16, info);
    }
    for (int i = 0; i < 2; ++i) {
        threads[i] = CreateThread(NULL, 0, cancel_thread, &items[i], 0, NULL);
        REQUIRE(threads[i]);
    }
    REQUIRE(WaitForMultipleObjects(2, threads, TRUE, 10000) == WAIT_OBJECT_0);
    for (int i = 0; i < 2; ++i) {
        REQUIRE(items[i].passed == 1);
        CloseHandle(threads[i]);
        CloseHandle(items[i].ready);
        wgpuBufferRelease(items[i].own);
    }
    return 0;
}

int main(void) {
    const uint32_t expected[] = {7, 42, 0x01000000, 0xabcdefab};
    WGPUInstance instance = wgpuCreateInstance(NULL);
    REQUIRE(instance);
    WGPUAdapter adapter = NULL;
    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.backendType = WGPUBackendType_D3D12;
    WGPURequestAdapterCallbackInfo on_adapter = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    on_adapter.callback = adapter_ready;
    on_adapter.userdata1 = &adapter;
    wgpuInstanceRequestAdapter(instance, &options, on_adapter);
    REQUIRE(adapter);
    uint64_t first = wgpuAdapterGetPresentationTimestamp(adapter).nanoseconds;
    Sleep(12);
    uint64_t second = wgpuAdapterGetPresentationTimestamp(adapter).nanoseconds;
    REQUIRE(first != UINT64_MAX && second != UINT64_MAX && second > first);
    REQUIRE(second - first >= 1000000);
    printf("D3D12 presentation clock delta %llu ns\n", (unsigned long long)(second - first));

    // The pinned Vulkan HAL on Windows has no presentation clock.
    WGPUAdapter vk = NULL;
    options.backendType = WGPUBackendType_Vulkan;
    on_adapter.userdata1 = &vk;
    wgpuInstanceRequestAdapter(instance, &options, on_adapter);
    if (vk) {
        REQUIRE(wgpuAdapterGetPresentationTimestamp(vk).nanoseconds == UINT64_MAX);
        wgpuAdapterRelease(vk);
        puts("Vulkan presentation clock unavailable as expected");
    } else {
        puts("No Vulkan adapter, skipping fallback check");
    }
    WGPUDevice device = NULL;
    WGPURequestDeviceCallbackInfo on_device = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    on_device.callback = device_ready;
    on_device.userdata1 = &device;
    WGPUDeviceDescriptor desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    desc.deviceLostCallbackInfo.callback = lost;
    desc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    WGPUFeatureName invalid = WGPUFeatureName_Force32;
    desc.requiredFeatureCount = 1;
    desc.requiredFeatures = &invalid;
    WGPURequestDeviceCallbackInfo bad = on_device;
    bad.callback = rejected;
    wgpuAdapterRequestDevice(adapter, &desc, bad);
    REQUIRE(failed_request == 1 && failed_count == 1);
    desc.requiredFeatureCount = 0;
    desc.requiredFeatures = NULL;

    // Place a released-layout device extension against an inaccessible page.
    SYSTEM_INFO sys;
    GetSystemInfo(&sys);
    unsigned char *pages = (unsigned char *)VirtualAlloc(NULL, 2 * sys.dwPageSize, MEM_RESERVE, PAGE_NOACCESS);
    REQUIRE(pages && VirtualAlloc(pages, sys.dwPageSize, MEM_COMMIT, PAGE_READWRITE));
    REQUIRE(sizeof(WGPUDeviceExtras) == 4 * sizeof(void *));
    WGPUDeviceExtras *extras = (WGPUDeviceExtras *)(pages + sys.dwPageSize - sizeof(*extras));
    extras->chain.sType = (WGPUSType)WGPUSType_DeviceExtras;
    desc.nextInChain = &extras->chain;
    wgpuAdapterRequestDevice(adapter, &desc, on_device);
    REQUIRE(VirtualFree(pages, 0, MEM_RELEASE));
    REQUIRE(device);
    WGPUQueue queue = wgpuDeviceGetQueue(device);
    REQUIRE(queue);
    WGPUGlobalReport report = {0};
    WGPUQueue again = wgpuDeviceGetQueue(device);
    wgpuGenerateReport(instance, &report);
    REQUIRE(report.hub.queues.numKeptFromUser == 1);
    wgpuQueueRelease(again);
    WGPUPopErrorScopeCallbackInfo pop = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    pop.callback = popped;
    wgpuDevicePopErrorScope(device, pop);
    REQUIRE(pop_count == 1 && pop_status == WGPUPopErrorScopeStatus_Error);
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Internal);
    REQUIRE(test_surface(instance, device) == 0);
    REQUIRE(test_cancellation(device) == 0);
    REQUIRE(test_cross_cancel(device) == 0);
    WGPUBufferDescriptor buffer_desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    buffer_desc.size = sizeof(expected);
    buffer_desc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    WGPUBuffer upload = wgpuDeviceCreateBuffer(device, &buffer_desc);
    buffer_desc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    WGPUBuffer readback = wgpuDeviceCreateBuffer(device, &buffer_desc);
    REQUIRE(upload && readback);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, NULL);
    REQUIRE(encoder);
    wgpuCommandEncoderClearBuffer(encoder, upload, 0, 0);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, upload, 0, readback, 0, sizeof(expected));
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
    REQUIRE(commands);
    wgpuQueueWriteBuffer(queue, upload, 0, expected, sizeof(expected));
    WGPUSubmissionIndex index = wgpuQueueSubmitForIndex(queue, 1, &commands);
    REQUIRE(index != 0);
    WGPUMapAsyncStatus map_status = (WGPUMapAsyncStatus)0;
    WGPUBufferMapCallbackInfo on_map = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    on_map.callback = map_ready;
    on_map.userdata1 = &map_status;
    wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, sizeof(expected), on_map);
    REQUIRE(wgpuDevicePoll(device, (WGPUBool)0x100, &index) == 1);
    REQUIRE(map_status == WGPUMapAsyncStatus_Success);
    const void *actual = wgpuBufferGetConstMappedRange(readback, 0, sizeof(expected));
    REQUIRE(actual && memcmp(actual, expected, sizeof(expected)) == 0);
    REQUIRE(!wgpuBufferGetMappedRange(readback, 0, sizeof(expected)));
    uint32_t copy[4] = {0};
    REQUIRE(wgpuBufferReadMappedRange(readback, 0, copy, sizeof(copy)) == WGPUStatus_Success);
    REQUIRE(!memcmp(copy, expected, sizeof(copy)));
    REQUIRE(wgpuBufferWriteMappedRange(readback, 0, copy, sizeof(copy)) == WGPUStatus_Error);
    wgpuBufferUnmap(readback);

    buffer_desc.usage = WGPUBufferUsage_MapWrite | WGPUBufferUsage_CopySrc;
    buffer_desc.mappedAtCreation = 1;
    WGPUBuffer writable = wgpuDeviceCreateBuffer(device, &buffer_desc);
    REQUIRE(wgpuBufferGetMapState(writable) == WGPUBufferMapState_Mapped);
    REQUIRE(wgpuBufferWriteMappedRange(writable, 0, expected, sizeof(expected)) == WGPUStatus_Success);
    wgpuBufferUnmap(writable);
    REQUIRE(wgpuBufferGetMapState(writable) == WGPUBufferMapState_Unmapped);
    map_status = (WGPUMapAsyncStatus)0;
    wgpuBufferMapAsync(writable, WGPUMapMode_Write, 8, 8, on_map);
    wgpuDevicePoll(device, 1, NULL);
    REQUIRE(map_status == WGPUMapAsyncStatus_Success);
    uint32_t *part = (uint32_t *)wgpuBufferGetMappedRange(writable, 8, 8);
    REQUIRE(part && !((uintptr_t)part % 16) && part[1] == expected[3]);
    REQUIRE(!wgpuBufferGetConstMappedRange(writable, 8, 8));
    part[0] = 123;
    wgpuBufferUnmap(writable);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    encoder = wgpuDeviceCreateCommandEncoder(device, NULL);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, writable, 0, readback, 0, sizeof(copy));
    commands = wgpuCommandEncoderFinish(encoder, NULL);
    wgpuQueueSubmit(queue, 1, &commands);
    wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, sizeof(copy), on_map);
    wgpuDevicePoll(device, 1, NULL);
    REQUIRE(wgpuBufferReadMappedRange(readback, 0, copy, sizeof(copy)) == WGPUStatus_Success);
    REQUIRE(copy[0] == 7 && copy[1] == 42 && copy[2] == 123 && copy[3] == expected[3]);
    wgpuBufferUnmap(readback);
    wgpuBufferRelease(writable);
    wgpuDevicePopErrorScope(device, pop);
    REQUIRE(pop_count == 2 && pop_status == WGPUPopErrorScopeStatus_Success && pop_type == WGPUErrorType_NoError);
    wgpuDevicePopErrorScope(device, pop);
    REQUIRE(pop_count == 3 && pop_status == WGPUPopErrorScopeStatus_Success && pop_type == WGPUErrorType_NoError);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
    WGPUTextureDescriptor tex_desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
    tex_desc.size.width = tex_desc.size.height = tex_desc.size.depthOrArrayLayers = 1;
    tex_desc.usage = WGPUTextureUsage_TextureBinding;
    tex_desc.format = WGPUTextureFormat_RGBA8Unorm;
    WGPUTextureBindingViewDimension ext = WGPU_TEXTURE_BINDING_VIEW_DIMENSION_INIT;
    ext.chain.next = &ext.chain;
    tex_desc.nextInChain = &ext.chain;
    WGPUTexture invalid_tex = wgpuDeviceCreateTexture(device, &tex_desc);
    REQUIRE(invalid_tex);
    wgpuTextureRelease(invalid_tex);
    wgpuDevicePopErrorScope(device, pop);
    REQUIRE(pop_count == 4 && pop_type == WGPUErrorType_Validation);
    buffer_desc.usage = WGPUBufferUsage_CopySrc;
    WGPUBuffer held = wgpuDeviceCreateBuffer(device, &buffer_desc);
    REQUIRE(wgpuBufferGetMapState(held) == WGPUBufferMapState_Mapped);
    map_status = (WGPUMapAsyncStatus)0;
    wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, sizeof(copy), on_map);
    REQUIRE(wgpuBufferGetMapState(readback) == WGPUBufferMapState_Pending);
    wgpuBufferRelease(upload);
    wgpuQueueRelease(queue);
    wgpuDeviceRelease(device);
    REQUIRE(lost_count == 1 && failed_count == 1);
    REQUIRE(map_status == WGPUMapAsyncStatus_Aborted);
    REQUIRE(wgpuBufferGetMapState(held) == WGPUBufferMapState_Unmapped);
    wgpuBufferRelease(held);
    wgpuBufferRelease(readback);
    wgpuGenerateReport(instance, &report);
    REQUIRE(!report.hub.devices.numKeptFromUser && !report.hub.queues.numKeptFromUser);
    REQUIRE(!report.hub.buffers.numKeptFromUser && !report.surfaces.numKeptFromUser);
    wgpuAdapterRelease(adapter);
    wgpuInstanceRelease(instance);
    printf("D3D12 ABI, submit, mapping, cancellation, surface, error and loss checks passed (0x%08x)\n", wgpuGetVersion());
    return 0;
}
