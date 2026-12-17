use std::sync::Arc;

use rspack_cacheable::{
  __private::rkyv::{Archive, Deserialize, Serialize, bytecheck::CheckBytes},
  ContextGuard, Deserializer, Serializer, Validator, from_bytes, to_bytes,
};
use rspack_error::Result;
use rspack_paths::{Utf8Path, Utf8PathBuf};

use crate::RuntimeNames;

/// Internal cacheable context for serialization and deserialization
#[derive(Debug, Clone)]
pub(crate) struct Context {
  portable_project_root: Option<Utf8PathBuf>,
  /// The runtime names [`crate::RuntimeSpec`] deserialization interns into,
  /// passed per decode call by the compilation that owns the cache entry.
  runtime_names: Option<Arc<RuntimeNames>>,
}

impl rspack_cacheable::CacheableContext for Context {
  fn project_root(&self) -> Option<&Utf8Path> {
    self.portable_project_root.as_deref()
  }
}

/// The runtime names registered in the cacheable context, if any.
pub(crate) fn runtime_names_of<'a>(guard: &'a ContextGuard<'_>) -> Option<&'a Arc<RuntimeNames>> {
  let context: &'a dyn rspack_cacheable::CacheableContext = &**guard;
  (context as &dyn std::any::Any)
    .downcast_ref::<Context>()?
    .runtime_names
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
/// let my_data: MyType = codec.decode(&bytes, None)?;
/// ```
#[derive(Debug, Clone)]
pub struct CacheCodec {
  portable_project_root: Option<Utf8PathBuf>,
}

impl CacheCodec {
  pub fn new(portable_project_root: Option<Utf8PathBuf>) -> Self {
    Self {
      portable_project_root,
    }
  }

  pub fn encode<T>(&self, data: &T) -> Result<Vec<u8>>
  where
    T: for<'a> Serialize<Serializer<'a>>,
  {
    let context = Context {
      portable_project_root: self.portable_project_root.clone(),
      runtime_names: None,
    };
    to_bytes(data, &context).map_err(rspack_error::Error::from_error)
  }

  /// Decodes a cached value. `runtime_names` is the compilation's runtime
  /// names; a cached [`crate::RuntimeSpec`] interns its names into them.
  pub fn decode<T>(&self, bytes: &[u8], runtime_names: Option<&Arc<RuntimeNames>>) -> Result<T>
  where
    T: Archive,
    T::Archived: for<'a> CheckBytes<Validator<'a>> + Deserialize<T, Deserializer>,
  {
    let context = Context {
      portable_project_root: self.portable_project_root.clone(),
      runtime_names: runtime_names.cloned(),
    };
    from_bytes(bytes, &context).map_err(rspack_error::Error::from_error)
  }
}
