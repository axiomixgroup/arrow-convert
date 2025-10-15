#![cfg_attr(not(target_os = "windows"), doc = include_str!("../README.md"))]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

pub mod deserialize;
pub mod field;
pub mod serialize;

// The proc macro is implemented in derive_internal, and re-exported by this
// crate. This is because a single crate can not define both a proc macro and a
// macro_rules macro.
#[cfg(feature = "arrow_convert_derive")]
#[doc(hidden)]
pub use arrow_convert_derive::{ArrowDeserialize, ArrowField, ArrowSerialize};

// Test README with doctests
#[cfg_attr(not(target_os = "windows"), doc = include_str!("../README.md"))]
#[cfg(doctest)]
struct ReadmeDoctests;

mod features;

#[cfg(test)]
mod tests {
    use crate::deserialize::TryIntoCollection;
    use crate::serialize::TryIntoArrow;
    use arrow::array::{Array, StructArray};

    #[test]
    fn test_tuple_serialization() {
        // Test tuple serialization and deserialization
        let tuples = vec![(42i32, "hello".to_string()), (24i32, "world".to_string())];

        // Serialize to Arrow
        let array: std::sync::Arc<dyn arrow::array::Array> = tuples.try_into_arrow().unwrap();

        // Check that it's a StructArray
        let struct_array = array.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(struct_array.num_columns(), 2);

        // Check field names
        let fields = struct_array.fields();
        assert_eq!(fields[0].name(), "0");
        assert_eq!(fields[1].name(), "1");

        // Deserialize back
        let deserialized: Vec<(i32, String)> = array.try_into_collection().unwrap();

        // Check that we got back the original data
        assert_eq!(tuples, deserialized);
    }

    #[test]
    fn test_3tuple_serialization() {
        // Test 3-tuple serialization and deserialization
        let tuples = vec![(42i32, "hello".to_string(), true), (24i32, "world".to_string(), false)];

        // Serialize to Arrow
        let array: std::sync::Arc<dyn arrow::array::Array> = tuples.try_into_arrow().unwrap();

        // Check that it's a StructArray
        let struct_array = array.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(struct_array.num_columns(), 3);

        // Check field names
        let fields = struct_array.fields();
        assert_eq!(fields[0].name(), "0");
        assert_eq!(fields[1].name(), "1");
        assert_eq!(fields[2].name(), "2");

        // Deserialize back
        let deserialized: Vec<(i32, String, bool)> = array.try_into_collection().unwrap();

        // Check that we got back the original data
        assert_eq!(tuples, deserialized);
    }

    #[test]
    fn test_tuple_vector_serialization() {
        // Test vector of 2-tuples serialization and deserialization
        let tuples: Vec<(i32, String)> = vec![
            (42i32, "hello".to_string()),
            (24i32, "world".to_string()),
            (12i32, "test".to_string()),
        ];

        // Serialize to Arrow
        let array: std::sync::Arc<dyn arrow::array::Array> = tuples.try_into_arrow().unwrap();

        // Debug: print the array type
        println!("Array type: {}", array.data_type());

        // Vec<(A, B)> should serialize to a StructArray where each tuple becomes a row
        // and each tuple field becomes a column. This is the correct and efficient representation.
        if let Some(struct_array) = array.as_any().downcast_ref::<StructArray>() {
            assert_eq!(struct_array.num_columns(), 2); // 2 fields in the tuple
            assert_eq!(struct_array.len(), 3); // 3 tuples in the vector
            println!(
                "Success: Vec<(A, B)> serialized as StructArray with {} columns and {} rows",
                struct_array.num_columns(),
                struct_array.len()
            );
        } else {
            panic!("Expected StructArray, got {}", array.data_type());
        }

        // Deserialize back
        let deserialized: Vec<(i32, String)> = array.try_into_collection().unwrap();

        // Check that we got back the original data
        assert_eq!(tuples, deserialized);
    }
}
