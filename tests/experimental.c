// Real GPU validation. The Vulkan adapter must support the requested features.
#include "wgpu.h"
#include <stdio.h>
#include <string.h>

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test); return 1; } } while (0)

static int errors;
static void adapter_ready(WGPURequestAdapterStatus status, WGPUAdapter adapter,
                          WGPUStringView message, void *out, void *unused) {
    if (status == WGPURequestAdapterStatus_Success) *(WGPUAdapter *)out = adapter;
}
static void device_ready(WGPURequestDeviceStatus status, WGPUDevice device,
                         WGPUStringView message, void *out, void *unused) {
    if (status == WGPURequestDeviceStatus_Success) *(WGPUDevice *)out = device;
    else fprintf(stderr, "Request device: %.*s\n", (int)message.length, message.data);
}
static void error_callback(WGPUDevice const *device, WGPUErrorType type,
                           WGPUStringView message, void *user, void *unused) {
    fprintf(stderr, "Device error: %.*s\n", (int)message.length, message.data);
    errors++;
}
static void map_ready(WGPUMapAsyncStatus status, WGPUStringView message,
                      void *out, void *unused) {
    *(WGPUMapAsyncStatus *)out = status;
}

static WGPUStringView string_view(const char *text) {
    WGPUStringView view = { text, strlen(text) };
    return view;
}
static WGPUShaderModule shader(WGPUDevice device, const char *text) {
    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = string_view(text);
    WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    desc.nextInChain = &source.chain;
    return wgpuDeviceCreateShaderModule(device, &desc);
}
static WGPUBuffer buffer(WGPUDevice device, WGPUBufferUsage usage, size_t size) {
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.size = size;
    desc.usage = usage;
    return wgpuDeviceCreateBuffer(device, &desc);
}
static int readback(WGPUDevice device, WGPUQueue queue, WGPUCommandEncoder encoder,
                    WGPUBuffer result, void *bytes, size_t size) {
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
    CHECK(commands && !errors);
    WGPUSubmissionIndex index = wgpuQueueSubmitForIndex(queue, 1, &commands);
    CHECK(index && !errors);
    WGPUMapAsyncStatus status = (WGPUMapAsyncStatus)0;
    WGPUBufferMapCallbackInfo map = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    map.callback = map_ready;
    map.userdata1 = &status;
    wgpuBufferMapAsync(result, WGPUMapMode_Read, 0, size, map);
    wgpuDevicePoll(device, 1, &index);
    CHECK(status == WGPUMapAsyncStatus_Success);
    CHECK(wgpuBufferReadMappedRange(result, 0, bytes, size) == WGPUStatus_Success);
    wgpuBufferUnmap(result);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    return 0;
}

static void validation(WGPUPopErrorScopeStatus status, WGPUErrorType type,
                       WGPUStringView message, void *out, void *unused) {
    if (status == WGPUPopErrorScopeStatus_Success && type == WGPUErrorType_Validation && message.length)
        ++*(int *)out;
}

static int rejected(WGPUDevice device, WGPUMeshPipelineDescriptor *pipeline) {
    int count = 0;
    WGPUPopErrorScopeCallbackInfo pop = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    pop.callback = validation;
    pop.userdata1 = &count;
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
    CHECK(!wgpuDeviceCreateMeshPipeline(device, pipeline));
    wgpuDevicePopErrorScope(device, pop);
    CHECK(count == 1 && !errors);
    return 0;
}

static int mesh_test(WGPUDevice device, WGPUQueue queue, int task, int multi) {
    // Each draw writes one scissored band. The last band stays black.
    const char *plain =
        "enable wgpu_mesh_shader;\n"
        "struct V { @builtin(position) pos: vec4f }\n"
        "struct P { @builtin(triangle_indices) corners: vec3u }\n"
        "struct Geometry { @builtin(vertices) v: array<V,3>, @builtin(primitives) p: array<P,1>,"
        " @builtin(vertex_count) nv: u32, @builtin(primitive_count) np: u32 }\n"
        "var<workgroup> geometry: Geometry;\n";
    const char *payload =
        "struct Payload { green: f32 }\nvar<task_payload> data: Payload;\n"
        "@task @payload(data) @workgroup_size(1) fn spawn() -> @builtin(mesh_task_size) vec3u {"
        " data.green = 1.0; return vec3u(1); }\n@payload(data) ";
    const char *body =
        "@mesh(geometry) @workgroup_size(1) fn emit() {"
        " geometry.nv = 3u; geometry.np = 1u; geometry.p[0].corners = vec3u(0,1,2);"
        " geometry.v[0].pos = vec4f(-1,-1,0,1); geometry.v[1].pos = vec4f(3,-1,0,1);"
        " geometry.v[2].pos = vec4f(-1,3,0,1); %s }\n"
        "@fragment fn color() -> @location(0) vec4f { return vec4f(0,1,0,1); }";
    char source[2048];
    int n = snprintf(source, sizeof source, "%s%s", plain, task ? payload : "");
    CHECK(n > 0 && n < (int)sizeof source);
    int m = snprintf(source + n, sizeof source - n, body,
                     task ? "geometry.v[0].pos.x = -data.green;" : "");
    CHECK(m > 0 && m < (int)sizeof source - n);
    WGPUShaderModule module = shader(device, source);
    CHECK(module && !errors);
    WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = WGPUTextureFormat_RGBA8Unorm;
    WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
    frag.module = module;
    frag.targetCount = 1;
    frag.targets = &target;
    WGPUTaskState producer = WGPU_COMPUTE_STATE_INIT;
    producer.module = module;
    WGPUMeshPipelineDescriptor pipeline = {0};
    pipeline.mesh.module = module;
    pipeline.mesh.entryPoint = string_view("emit");
    pipeline.task = task ? &producer : NULL;
    pipeline.fragment = &frag;
    pipeline.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    pipeline.multisample.count = 1;
    pipeline.multisample.mask = UINT32_MAX;
    frag.module = NULL;
    CHECK(!rejected(device, &pipeline));
    frag.module = module;
    frag.targets = NULL;
    CHECK(!rejected(device, &pipeline));
    frag.targets = &target;
    frag.constantCount = 1;
    CHECK(!rejected(device, &pipeline));
    frag.constantCount = 0;
    WGPUChainedStruct invalid = {0};
    invalid.next = &invalid;
    target.nextInChain = &invalid;
    CHECK(!rejected(device, &pipeline));
    target.nextInChain = NULL;
    WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    entry.visibility = WGPUShaderStage_Mesh | WGPUShaderStage_Task;
    entry.buffer.type = WGPUBufferBindingType_Uniform;
    WGPUBindGroupLayoutDescriptor layout_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    layout_desc.entries = &entry;
    layout_desc.entryCount = 1;
    WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(device, &layout_desc);
    CHECK(layout && !errors);
    wgpuBindGroupLayoutRelease(layout);
    WGPURenderPipeline graphics = wgpuDeviceCreateMeshPipeline(device, &pipeline);
    CHECK(graphics && !errors);
    WGPUTextureDescriptor texture_desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
    texture_desc.format = target.format;
    texture_desc.size.width = 5;
    texture_desc.size.height = texture_desc.size.depthOrArrayLayers = 1;
    texture_desc.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    WGPUTexture texture = wgpuDeviceCreateTexture(device, &texture_desc);
    WGPUTextureView view = wgpuTextureCreateView(texture, NULL);
    WGPURenderPassColorAttachment attachment = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    attachment.view = view;
    attachment.loadOp = WGPULoadOp_Clear;
    attachment.storeOp = WGPUStoreOp_Store;
    WGPURenderPassDescriptor draw = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    draw.colorAttachmentCount = 1;
    draw.colorAttachments = &attachment;
    // Offset zero has no work. Offset 12 dispatches one group and offset
    // 24 dispatches none. Count words at 36 and 40 select two or zero.
    const uint32_t groups[] = {0,0,0, 1,1,1, 0,0,0, 2,0};
    WGPUBuffer indirect = buffer(device, WGPUBufferUsage_Indirect | WGPUBufferUsage_CopyDst, sizeof groups);
    wgpuQueueWriteBuffer(queue, indirect, 0, groups, sizeof groups);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, NULL);
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &draw);
    wgpuRenderPassEncoderSetPipeline(pass, graphics);
    wgpuRenderPassEncoderSetScissorRect(pass, 0, 0, 1, 1);
    wgpuRenderPassEncoderDrawMeshTasks(pass, 1, 1, 1);
    wgpuRenderPassEncoderSetScissorRect(pass, 1, 0, 1, 1);
    wgpuRenderPassEncoderDrawMeshTasksIndirect(pass, indirect, 12);
    wgpuRenderPassEncoderSetScissorRect(pass, 2, 0, 1, 1);
    wgpuRenderPassEncoderMultiDrawMeshTasksIndirect(pass, indirect, 0, 2);
    if (multi) {
        int invalid_offsets = 0;
        WGPUPopErrorScopeCallbackInfo pop = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
        pop.callback = validation;
        pop.userdata1 = &invalid_offsets;
        wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
        wgpuRenderPassEncoderMultiDrawMeshTasksIndirectCount(pass, indirect, 0, indirect, 1, 2);
        wgpuDevicePopErrorScope(device, pop);
        CHECK(invalid_offsets == 1);
        wgpuRenderPassEncoderSetScissorRect(pass, 3, 0, 1, 1);
        wgpuRenderPassEncoderMultiDrawMeshTasksIndirectCount(pass, indirect, 0, indirect, 36, 2);
        wgpuRenderPassEncoderSetScissorRect(pass, 4, 0, 1, 1);
        wgpuRenderPassEncoderMultiDrawMeshTasksIndirectCount(pass, indirect, 12, indirect, 40, 1);
    }
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    CHECK(!errors);
    uint32_t pixels[5];
    WGPUBuffer result = buffer(device, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, sizeof pixels);
    WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    from.texture = texture;
    WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    to.buffer = result;
    wgpuCommandEncoderCopyTextureToBuffer(encoder, &from, &to, &texture_desc.size);
    CHECK(!readback(device, queue, encoder, result, pixels, sizeof pixels));
    for (int i = 0; i < 5; i++)
        CHECK(pixels[i] == (i < 3 + multi ? 0xff00ff00U : 0U));
    printf("Mesh task=%d: %d dispatch paths and clear pixel verified\n", task, 3 + multi);
    wgpuBufferRelease(result);
    wgpuBufferRelease(indirect);
    wgpuTextureViewRelease(view);
    wgpuTextureRelease(texture);
    wgpuRenderPipelineRelease(graphics);
    wgpuShaderModuleRelease(module);
    return 0;
}

int main(void) {
    WGPUInstance instance = wgpuCreateInstance(NULL);
    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.backendType = WGPUBackendType_Vulkan;
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPUAdapter adapter = NULL;
    WGPURequestAdapterCallbackInfo ready = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    ready.callback = adapter_ready;
    ready.userdata1 = &adapter;
    wgpuInstanceRequestAdapter(instance, &options, ready);
    CHECK(adapter);
    WGPUFeatureName features[] = {
        (WGPUFeatureName)WGPUNativeFeature_ExperimentalMeshShader,
        (WGPUFeatureName)WGPUNativeFeature_MultiDrawIndirectCount
    };
    CHECK(wgpuAdapterHasFeature(adapter, features[0]));
    int multi = wgpuAdapterHasFeature(adapter, features[1]) != 0;
    WGPUDevice device = NULL;
    WGPURequestDeviceCallbackInfo created = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    created.callback = device_ready;
    created.userdata1 = &device;
    WGPUDeviceDescriptor desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    desc.requiredFeatures = features;
    desc.requiredFeatureCount = 1 + multi;
    desc.uncapturedErrorCallbackInfo.callback = error_callback;
    WGPUExperimentalFeatures experimental = {0};
    experimental.chain.sType = (WGPUSType)WGPUSType_ExperimentalFeatures;
    desc.nextInChain = &experimental.chain;
    wgpuAdapterRequestDevice(adapter, &desc, created);
    CHECK(!device);
    experimental.enabled = 1;
    wgpuAdapterRequestDevice(adapter, &desc, created);
    CHECK(device && wgpuDeviceHasFeature(device, features[0]));
    WGPUQueue queue = wgpuDeviceGetQueue(device);
    CHECK(!mesh_test(device, queue, 0, multi));
    CHECK(!mesh_test(device, queue, 1, multi));
    wgpuQueueRelease(queue);
    wgpuDeviceRelease(device);
    wgpuAdapterRelease(adapter);
    wgpuInstanceRelease(instance);
    return errors != 0;
}
