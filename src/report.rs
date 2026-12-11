use crate::native;
use parking_lot::Mutex;
use std::mem::size_of;
use std::sync::Arc;

#[derive(Default)]
struct Counts(Mutex<Usage>);

#[derive(Default)]
struct Usage {
    live: usize,
    high_water: usize,
}

macro_rules! resource_counts {
    ($($kind:ident, $field:ident, $resource:ty);+ $(;)?) => {
        #[derive(Clone, Copy)]
        pub(crate) enum Kind {
            Surface,
            $($kind,)+
        }

        // Field names match the public C report.
        #[allow(non_snake_case)]
        #[derive(Default)]
        pub(crate) struct Reports {
            surfaces: Counts,
            $($field: Counts,)+
        }

        impl Reports {
            fn counts(&self, kind: Kind) -> &Counts {
                match kind {
                    Kind::Surface => &self.surfaces,
                    $(Kind::$kind => &self.$field,)+
                }
            }

            pub(crate) fn snapshot(&self) -> native::WGPUGlobalReport {
                native::WGPUGlobalReport {
                    surfaces: self.surfaces.snapshot::<Arc<wgc::instance::Surface>>(),
                    hub: native::WGPUHubReport {
                        pipelineCaches: Counts::default().snapshot::<Arc<wgc::pipeline::PipelineCache>>(),
                        $($field: self.$field.snapshot::<Arc<$resource>>(),)+
                    },
                }
            }
        }
    };
}

resource_counts! {
    Adapter, adapters, wgc::instance::Adapter;
    Device, devices, wgc::device::Device;
    Queue, queues, wgc::device::queue::Queue;
    PipelineLayout, pipelineLayouts, wgc::binding_model::PipelineLayout;
    ShaderModule, shaderModules, wgc::pipeline::ShaderModule;
    BindGroupLayout, bindGroupLayouts, wgc::binding_model::BindGroupLayout;
    BindGroup, bindGroups, wgc::binding_model::BindGroup;
    CommandBuffer, commandBuffers, wgc::command::CommandBuffer;
    RenderBundle, renderBundles, wgc::command::RenderBundle;
    RenderPipeline, renderPipelines, wgc::pipeline::RenderPipeline;
    ComputePipeline, computePipelines, wgc::pipeline::ComputePipeline;
    QuerySet, querySets, wgc::resource::QuerySet;
    Buffer, buffers, wgc::resource::Buffer;
    Texture, textures, wgc::resource::Texture;
    TextureView, textureViews, wgc::resource::TextureView;
    Sampler, samplers, wgc::resource::Sampler;
}

impl Counts {
    fn snapshot<T>(&self) -> native::WGPURegistryReport {
        let Usage { live, high_water } = *self.0.lock();
        native::WGPURegistryReport {
            numAllocated: live,
            numKeptFromUser: live,
            numReleasedFromUser: high_water.saturating_sub(live),
            elementSize: size_of::<T>(),
        }
    }
}

pub(crate) struct Reported {
    reports: Arc<Reports>,
    kind: Kind,
}

impl Reports {
    pub(crate) fn track(self: &Arc<Self>, kind: Kind) -> Reported {
        let mut usage = self.counts(kind).0.lock();
        usage.live += 1;
        usage.high_water = usage.high_water.max(usage.live);
        Reported {
            reports: self.clone(),
            kind,
        }
    }
}

impl Drop for Reported {
    fn drop(&mut self) {
        self.reports.counts(self.kind).0.lock().live -= 1;
    }
}
