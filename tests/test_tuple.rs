use arrow_convert::{ArrowDeserialize, ArrowSerialize, ArrowField};
use arrow::array::StructArray;

#[test]
fn test_tuple_serialization() {
    // Test tuple serialization and deserialization
    let tuples = vec![
        (42i32, "hello".to_string()),
        (24i32, "world".to_string()),
    ];

    // Serialize to Arrow
    let array = tuples.try_into_arrow().unwrap();
    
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
