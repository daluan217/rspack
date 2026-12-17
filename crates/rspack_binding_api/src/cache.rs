use std::{
  sync::{Arc, OnceLock},
  time::{Duration, Instant},
};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use rspack_core::{Cache, CompilerOptions, InfrastructureLogSink, RuntimeNamePool, create_cache};
use rspack_fs::{NativeFileSystem, ReadableFileSystem};

/// One shared cache, initialized from the first compiler that uses it.
#[napi]
pub struct JsCache {
  cache: OnceLock<(Arc<Cache>, Arc<RuntimeNamePool>)>,
  build_start: Instant,
}

impl JsCache {
  pub fn get_or_initialize(
    &self,
    options: &CompilerOptions,
    input_filesystem: Arc<dyn ReadableFileSystem>,
    infrastructure_log_sink: Arc<dyn InfrastructureLogSink>,
  ) -> (Arc<Cache>, Arc<RuntimeNamePool>) {
    let (cache, runtime_name_pool) = self.cache.get_or_init(|| {
      let runtime_name_pool = Arc::new(RuntimeNamePool::default());
      let cache = Arc::new(create_cache(
        options,
        input_filesystem,
        infrastructure_log_sink,
        runtime_name_pool.clone(),
      ));
      (cache, runtime_name_pool)
    });
    (cache.clone(), runtime_name_pool.clone())
  }
}

#[napi]
impl JsCache {
  #[napi(constructor)]
  pub fn new() -> Self {
    Self {
      cache: OnceLock::new(),
      build_start: Instant::now(),
    }
  }

  #[napi]
  pub fn begin_idle(&mut self) {
    let build_time = self.build_start.elapsed();
    if let Some((cache, _)) = self.cache.get() {
      cache.begin_idle(build_time);
    }
  }

  #[napi]
  pub fn end_idle(&mut self) {
    if let Some((cache, _)) = self.cache.get() {
      cache.end_idle();
    }
    self.build_start = Instant::now();
  }

  #[napi(ts_return_type = "Promise<void>")]
  pub fn shutdown<'env>(&self, env: &'env Env) -> napi::Result<PromiseRaw<'env, ()>> {
    // Own storage until shutdown completes, independently of the JS wrapper.
    let cache = self.cache.get().map(|(cache, _)| cache.clone());
    rspack_napi::runtime::promise_from_future(env, async move {
      if let Some(cache) = cache {
        cache.shutdown().await;
      }
      Ok(())
    })
  }
}
