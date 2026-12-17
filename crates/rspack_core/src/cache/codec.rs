use std::sync::Arc;

use rspack_cacheable::{
  __private::rkyv::{Archive, Deserialize, Serialize, bytecheck::CheckBytes},
  ContextGuard, Deserializer, Serializer, Validator, from_bytes, to_bytes,
};
use rspack_error::Result;
use rspack_paths::{Utf8Path, Utf8PathBuf};

use crate::RuntimeNamePool;

/// Internal cacheable context for serialization
#[derive(Debug, Clone)]
pub(crate) struct Context {
  portable_project_root: Option<Utf8PathBuf>,
  /// The pool [`crate::RuntimeSpec`] deserialization interns its runtime names
  /// into. Caches that never hold a runtime spec (the loader cache) leave it
  /// empty.
  runtime_name_pool: Option<Arc<RuntimeNamePool>>,
}

impl rspack_cacheable::CacheableContext for Context {
  fn project_root(&self) -> Option<&Utf8Path> {
    self.portable_project_root.as_deref()
  }
}

/// The runtime name pool registered in the cacheable context, if any.
pub(crate) fn runtime_name_pool_of<'a>(
  guard: &'a ContextGuard<'_>,
) -> Option<&'a Arc<RuntimeNamePool>> {
  let context: &'a dyn rspack_cacheable::CacheableContext = &**guard;
  (context as &dyn std::any::Any)
    .downcast_ref::<Context>()?
    .runtime_name_pool
    .as_ref()
}

/// Cache codec for encoding and decoding cacheable data
///
/// This struct encapsulates the serialization and deserialization logic,
/// automatically passing the project context to rspack_cacheable's to_bytes and from_bytes.
///
/// # Example
///
/// ```ignore
/// let codec = CacheCodec::new(portable_project_root);
///
/// // Encode data to bytes
/// let bytes = codec.encode(&my_data)?;
///
/// // Decode bytes back to data
/// let my_data: MyType = codec.decode(&bytes)?;
/// ```
#[derive(Debug, Clone)]
pub struct CacheCodec {
  context: Context,
}

impl CacheCodec {
  pub fn new(
    portable_project_root: Option<Utf8PathBuf>,
    runtime_name_pool: Option<Arc<RuntimeNamePool>>,
  ) -> Self {
    Self {
      context: Context {
        portable_project_root,
        runtime_name_pool,
      },
    }
  }

  pub fn encode<T>(&self, data: &T) -> Result<Vec<u8>>
  where
    T: for<'a> Serialize<Serializer<'a>>,
  {
    to_bytes(data, &self.context).map_err(rspack_error::Error::from_error)
  }

  pub fn decode<T>(&self, bytes: &[u8]) -> Result<T>
  where
    T: Archive,
    T::Archived: for<'a> CheckBytes<Validator<'a>> + Deserialize<T, Deserializer>,
  {
    from_bytes(bytes, &self.context).map_err(rspack_error::Error::from_error)
  }
}
