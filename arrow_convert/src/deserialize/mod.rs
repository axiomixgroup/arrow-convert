//! Implementation and traits for deserializing from Arrow.
mod iterable;
pub use iterable::*;

use arrow::{
    array::*,
    buffer::{Buffer, ScalarBuffer},
    datatypes::{self, ArrowNativeType, ArrowPrimitiveType, Decimal128Type},
};
use chrono::{NaiveDate, NaiveDateTime};

use crate::field::*;

/// Implemented by [`ArrowField`] that can be deserialized from arrow
pub trait ArrowDeserialize: ArrowField + Sized
where
    Self::ArrayType: ArrowArray,
{
    /// The `arrow::Array` type corresponding to this field
    type ArrayType;

    /// Deserialize this field from arrow
    fn arrow_deserialize(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> Option<<Self as ArrowField>::Type>;

    #[inline]
    #[doc(hidden)]
    /// For internal use only
    ///
    /// This is an ugly hack to allow generating a blanket Option<T> deserialize.
    /// Ideally we would be able to capture the optional field of the iterator via
    /// something like  T::ArrayType: ArrowArrayIterable<Item=Option<E>>,
    /// However, the E parameter seems to confuse the borrow checker if it's a reference.
    fn arrow_deserialize_internal(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> <Self as ArrowField>::Type {
        Self::arrow_deserialize(v).unwrap()
    }
}

/// Internal trait used to support deserialization and iteration of structs, and nested struct lists
///
/// Trivial pass-thru implementations are provided for arrow arrays that implement ArrowArrayIterable.
///
/// The derive macro generates implementations for typed struct arrays.
#[doc(hidden)]
pub trait ArrowArray
where
    Self: ArrowArrayIterable,
{
    type BaseArrayType: Array;

    // Returns a typed iterator to the underlying elements of the array from an untyped Array reference.
    fn iter_from_array_ref(b: &dyn Array) -> <Self as ArrowArrayIterable>::Iter<'_>;
}

// Macro to facilitate implementation for numeric types and numeric arrays.
macro_rules! impl_arrow_deserialize_primitive {
    ($physical_type:ty, $primitive_type:ty) => {
        impl ArrowDeserialize for $physical_type {
            type ArrayType = PrimitiveArray<$primitive_type>;

            #[inline]
            fn arrow_deserialize<'a>(v: Option<<$primitive_type as ArrowPrimitiveType>::Native>) -> Option<Self> {
                v
            }
        }

        impl_arrow_array!(PrimitiveArray<$primitive_type>);
    };
}

macro_rules! impl_arrow_array {
    ($array:ty) => {
        impl ArrowArray for $array {
            type BaseArrayType = Self;

            #[inline]
            fn iter_from_array_ref(b: &dyn Array) -> <Self as ArrowArrayIterable>::Iter<'_> {
                let b = b.as_any().downcast_ref::<Self::BaseArrayType>().unwrap();
                <Self as ArrowArrayIterable>::iter(b)
            }
        }
    };
}

// blanket implementation for optional fields
impl<T> ArrowDeserialize for Option<T>
where
    T: ArrowDeserialize,
    T::ArrayType: 'static + ArrowArray,
    T::ArrayType: ArrowArrayIterable,
{
    type ArrayType = <T as ArrowDeserialize>::ArrayType;

    #[inline]
    fn arrow_deserialize(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> Option<<Self as ArrowField>::Type> {
        Self::arrow_deserialize_internal(v).map(Some)
    }

    #[inline]
    fn arrow_deserialize_internal(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> <Self as ArrowField>::Type {
        <T as ArrowDeserialize>::arrow_deserialize(v)
    }
}

impl_arrow_deserialize_primitive!(u8, datatypes::UInt8Type);
impl_arrow_deserialize_primitive!(u16, datatypes::UInt16Type);
impl_arrow_deserialize_primitive!(u32, datatypes::UInt32Type);
impl_arrow_deserialize_primitive!(u64, datatypes::UInt64Type);
impl_arrow_deserialize_primitive!(i8, datatypes::Int8Type);
impl_arrow_deserialize_primitive!(i16, datatypes::Int16Type);
impl_arrow_deserialize_primitive!(i32, datatypes::Int32Type);
impl_arrow_deserialize_primitive!(i64, datatypes::Int64Type);
impl_arrow_deserialize_primitive!(half::f16, datatypes::Float16Type);
impl_arrow_deserialize_primitive!(f32, datatypes::Float32Type);
impl_arrow_deserialize_primitive!(f64, datatypes::Float64Type);

impl<const PRECISION: u8, const SCALE: i8> ArrowDeserialize for I128<PRECISION, SCALE> {
    type ArrayType = PrimitiveArray<Decimal128Type>;

    #[inline]
    fn arrow_deserialize<'a>(v: Option<i128>) -> Option<i128> {
        v
    }
}

impl_arrow_array!(PrimitiveArray<Decimal128Type>);

impl ArrowDeserialize for String {
    type ArrayType = StringArray;

    #[inline]
    fn arrow_deserialize(v: Option<&str>) -> Option<Self> {
        v.map(|t| t.to_string())
    }
}

impl ArrowDeserialize for LargeString {
    type ArrayType = LargeStringArray;

    #[inline]
    fn arrow_deserialize(v: Option<&str>) -> Option<String> {
        v.map(|t| t.to_string())
    }
}

impl ArrowDeserialize for bool {
    type ArrayType = BooleanArray;

    #[inline]
    fn arrow_deserialize(v: Option<bool>) -> Option<Self> {
        v
    }
}

impl ArrowDeserialize for NaiveDateTime {
    type ArrayType = TimestampNanosecondArray;

    #[inline]
    fn arrow_deserialize(v: Option<i64>) -> Option<Self> {
        v.and_then(arrow::temporal_conversions::timestamp_ns_to_datetime)
    }
}

impl ArrowDeserialize for NaiveDate {
    type ArrayType = Date32Array;

    #[inline]
    fn arrow_deserialize(v: Option<i32>) -> Option<Self> {
        v.and_then(|t| arrow::temporal_conversions::as_date::<datatypes::Date32Type>(t as i64))
    }
}

/// Iterator for for [`BufferBinaryArray`]
pub struct BufferBinaryArrayIter<'a> {
    index: usize,
    array: &'a BinaryArray,
}

impl<'a> Iterator for BufferBinaryArrayIter<'a> {
    type Item = Option<&'a [u8]>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.array.len() {
            None
        } else if self.array.is_valid(self.index) {
            // self.array.iter
            let value = self.array.value(self.index);
            self.index += 1;
            Some(Some(value))
        } else {
            self.index += 1;
            Some(None)
        }
    }
}

/// Internal `ArrowArray` helper to iterate over a `BinaryArray` while exposing Buffer slices
pub struct BufferBinaryArray;

impl ArrowArray for BufferBinaryArray {
    type BaseArrayType = BinaryArray;
    #[inline]
    fn iter_from_array_ref(a: &dyn Array) -> <Self as ArrowArrayIterable>::Iter<'_> {
        let b = a.as_any().downcast_ref::<Self::BaseArrayType>().unwrap();

        BufferBinaryArrayIter { index: 0, array: b }
    }
}

// Treat both Buffer and ScalarBuffer<u8> the same
impl ArrowDeserialize for Buffer {
    type ArrayType = BufferBinaryArray;

    #[inline]
    fn arrow_deserialize(v: Option<&[u8]>) -> Option<Self> {
        v.map(|t| t.into())
    }
}
impl ArrowDeserialize for ScalarBuffer<u8> {
    type ArrayType = BufferBinaryArray;

    #[inline]
    fn arrow_deserialize(v: Option<&[u8]>) -> Option<Self> {
        v.map(|t| ScalarBuffer::from(t.to_vec()))
    }
}

impl ArrowDeserialize for Vec<u8> {
    type ArrayType = BinaryArray;

    #[inline]
    fn arrow_deserialize(v: Option<&[u8]>) -> Option<Self> {
        v.map(|t| t.to_vec())
    }
}

impl ArrowDeserialize for LargeBinary {
    type ArrayType = LargeBinaryArray;

    #[inline]
    fn arrow_deserialize(v: Option<&[u8]>) -> Option<Vec<u8>> {
        v.map(|t| t.to_vec())
    }
}

impl<const SIZE: i32> ArrowDeserialize for FixedSizeBinary<SIZE> {
    type ArrayType = FixedSizeBinaryArray;

    #[inline]
    fn arrow_deserialize(v: Option<&[u8]>) -> Option<Vec<u8>> {
        v.map(|t| t.to_vec())
    }
}

impl<const SIZE: usize> ArrowDeserialize for [u8; SIZE] {
    type ArrayType = FixedSizeBinaryArray;

    #[inline]
    fn arrow_deserialize(v: Option<&[u8]>) -> Option<[u8; SIZE]> {
        v.map(|t| t.to_vec().try_into().unwrap())
    }
}

pub(crate) fn arrow_deserialize_vec_helper<T>(v: Option<ArrayRef>) -> Option<<Vec<T> as ArrowField>::Type>
where
    T: ArrowDeserialize + ArrowEnableVecForType + 'static,
    T::ArrayType: ArrowArrayIterable,
{
    use std::ops::Deref;
    v.map(|t| {
        arrow_array_deserialize_iterator_internal::<<T as ArrowField>::Type, T>(t.deref())
            .collect::<Vec<<T as ArrowField>::Type>>()
    })
}

// Blanket implementation for ScalarBuffer
impl<T, K> ArrowDeserialize for ScalarBuffer<T>
where
    K: ArrowPrimitiveType<Native = T>,
    T: ArrowDeserialize<ArrayType = PrimitiveArray<K>> + ArrowNativeType + ArrowEnableVecForType,
    <T as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    type ArrayType = ListArray;

    #[inline]
    fn arrow_deserialize(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> Option<<Self as ArrowField>::Type> {
        let t = v?;
        let array = t.as_any().downcast_ref::<PrimitiveArray<K>>().unwrap().values().clone();
        Some(array)
    }
}

// Blanket implementation for Vec
impl<T> ArrowDeserialize for Vec<T>
where
    T: ArrowDeserialize + ArrowEnableVecForType + 'static,
    <T as ArrowDeserialize>::ArrayType: 'static,
    <T as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    type ArrayType = ListArray;

    fn arrow_deserialize(v: Option<ArrayRef>) -> Option<<Self as ArrowField>::Type> {
        arrow_deserialize_vec_helper::<T>(v)
    }
}

impl<T> ArrowDeserialize for LargeVec<T>
where
    T: ArrowDeserialize + ArrowEnableVecForType + 'static,
    <T as ArrowDeserialize>::ArrayType: 'static,
    <T as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    type ArrayType = LargeListArray;

    fn arrow_deserialize(v: Option<ArrayRef>) -> Option<<Self as ArrowField>::Type> {
        arrow_deserialize_vec_helper::<T>(v)
    }
}

impl<T, const SIZE: i32> ArrowDeserialize for FixedSizeVec<T, SIZE>
where
    T: ArrowDeserialize + ArrowEnableVecForType + 'static,
    <T as ArrowDeserialize>::ArrayType: 'static,
    <T as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    type ArrayType = FixedSizeListArray;

    fn arrow_deserialize(v: Option<ArrayRef>) -> Option<<Self as ArrowField>::Type> {
        arrow_deserialize_vec_helper::<T>(v)
    }
}
impl<T, const SIZE: usize> ArrowDeserialize for [T; SIZE]
where
    T: ArrowDeserialize + ArrowEnableVecForType + 'static,
    <T as ArrowDeserialize>::ArrayType: 'static,
    <T as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    type ArrayType = FixedSizeListArray;

    fn arrow_deserialize(v: Option<ArrayRef>) -> Option<<Self as ArrowField>::Type> {
        let result = arrow_deserialize_vec_helper::<T>(v)?;
        let length = result.len();

        match <[<T as ArrowField>::Type; SIZE]>::try_from(result).ok() {
            None => panic!(
                "Expected size of {} deserializing array of type `{}`, got {}",
                std::any::type_name::<T>(),
                SIZE,
                length
            ),
            array => array,
        }
    }
}

impl_arrow_array!(BooleanArray);
impl_arrow_array!(StringArray);
impl_arrow_array!(LargeStringArray);
impl_arrow_array!(BinaryArray);
impl_arrow_array!(LargeBinaryArray);
impl_arrow_array!(FixedSizeBinaryArray);
impl_arrow_array!(ListArray);
impl_arrow_array!(LargeListArray);
impl_arrow_array!(FixedSizeListArray);
impl_arrow_array!(Date32Array);
impl_arrow_array!(Date64Array);
impl_arrow_array!(TimestampSecondArray);
impl_arrow_array!(TimestampMillisecondArray);
impl_arrow_array!(TimestampMicrosecondArray);
impl_arrow_array!(TimestampNanosecondArray);

/// Top-level API to deserialize from Arrow
pub trait TryIntoCollection<Collection, Element>
where
    Collection: FromIterator<Element>,
{
    /// Convert from a `arrow::Array` to any collection that implements the `FromIterator` trait
    fn try_into_collection(self) -> arrow::error::Result<Collection>
    where
        Element: ArrowDeserialize + ArrowField<Type = Element> + 'static;

    /// Same as `try_into_collection` except can coerce the conversion to a specific Arrow type. This is
    /// useful when the same rust type maps to one or more Arrow types for example `LargeString`.
    fn try_into_collection_as_type<ArrowType>(self) -> arrow::error::Result<Collection>
    where
        ArrowType: ArrowDeserialize + ArrowField<Type = Element> + 'static;
    //  <ArrowType as ArrowDeserialize>::ArrayType: ArrowArrayIterable;
}

/// Helper to return an iterator for elements from a [`arrow::array::Array`].
fn arrow_array_deserialize_iterator_internal<Element, Field>(b: &dyn Array) -> impl Iterator<Item = Element> + '_
where
    Field: ArrowDeserialize + ArrowField<Type = Element> + 'static,
    <Field as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    <<Field as ArrowDeserialize>::ArrayType as ArrowArray>::iter_from_array_ref(b)
        .map(<Field as ArrowDeserialize>::arrow_deserialize_internal)
}

/// Returns a typed iterator to a target type from an `arrow::Array`
pub fn arrow_array_deserialize_iterator_as_type<Element, ArrowType>(
    arr: &dyn Array,
) -> arrow::error::Result<impl Iterator<Item = Element> + '_>
where
    Element: 'static,
    ArrowType: ArrowDeserialize + ArrowField<Type = Element> + 'static,
    <ArrowType as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    if &<ArrowType as ArrowField>::data_type() != arr.data_type() {
        Err(arrow::error::ArrowError::InvalidArgumentError(format!(
            "Data type mismatch. Expected type={:#?} is_nullable={}, but was type={:#?} is_nullable={}",
            &<ArrowType as ArrowField>::data_type(),
            &<ArrowType as ArrowField>::is_nullable(),
            arr.data_type(),
            arr.is_nullable()
        )))
    } else {
        Ok(arrow_array_deserialize_iterator_internal::<Element, ArrowType>(
            arr,
        ))
    }
}

/// Return an iterator that deserializes an [`Array`] to an element of type T
pub fn arrow_array_deserialize_iterator<T>(arr: &dyn Array) -> arrow::error::Result<impl Iterator<Item = T> + '_>
where
    T: ArrowDeserialize + ArrowField<Type = T> + 'static,
    <T as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
{
    arrow_array_deserialize_iterator_as_type::<T, T>(arr)
}

impl<Collection, Element, ArrowArray> TryIntoCollection<Collection, Element> for ArrowArray
where
    Element: 'static,
    ArrowArray: std::borrow::Borrow<dyn Array>,
    Collection: FromIterator<Element>,
{
    fn try_into_collection(self) -> arrow::error::Result<Collection>
    where
        Element: ArrowDeserialize + ArrowField<Type = Element> + 'static,
        <Element as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
    {
        Ok(arrow_array_deserialize_iterator::<Element>(self.borrow())?.collect())
    }

    fn try_into_collection_as_type<ArrowType>(self) -> arrow::error::Result<Collection>
    where
        ArrowType: ArrowDeserialize + ArrowField<Type = Element> + 'static,
        <ArrowType as ArrowDeserialize>::ArrayType: ArrowArrayIterable,
    {
        Ok(arrow_array_deserialize_iterator_as_type::<Element, ArrowType>(self.borrow())?.collect())
    }
}

/// Custom array type for tuples (A, B)
pub struct TupleArray<A: ArrowDeserialize, B: ArrowDeserialize> {
    _phantom: std::marker::PhantomData<(A, B)>,
}

impl<A, B> ArrowArray for TupleArray<A, B>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable,
{
    type BaseArrayType = StructArray;

    #[inline]
    fn iter_from_array_ref(b: &dyn Array) -> <Self as ArrowArrayIterable>::Iter<'_> {
        use arrow::array::Array;
        use core::ops::Deref;

        let arr = b.as_any().downcast_ref::<StructArray>().unwrap();
        let values = arr.columns();
        let validity = arr.nulls();

        TupleIterator {
            field_0_iter: <A::ArrayType as ArrowArray>::iter_from_array_ref(values[0].deref()),
            field_1_iter: <B::ArrayType as ArrowArray>::iter_from_array_ref(values[1].deref()),
            validity_iter: validity
                .as_ref()
                .map(|x| x.iter())
                .unwrap_or_else(|| arrow::util::bit_iterator::BitIterator::new(&[], 0, 0)),
            has_validity: validity.as_ref().is_some(),
        }
    }
}

impl<A, B> ArrowArrayIterable for TupleArray<A, B>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable,
{
    type Item<'a> = Option<(A::Type, B::Type)>;
    type Iter<'a> = TupleIterator<'a, A, B>;

    fn iter(&self) -> Self::Iter<'_> {
        unimplemented!("Use iter_from_array_ref");
    }
}

/// Iterator for tuple deserialization
pub struct TupleIterator<'a, A, B>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable + 'a,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable + 'a,
{
    field_0_iter: <A::ArrayType as ArrowArrayIterable>::Iter<'a>,
    field_1_iter: <B::ArrayType as ArrowArrayIterable>::Iter<'a>,
    validity_iter: arrow::util::bit_iterator::BitIterator<'a>,
    has_validity: bool,
}

impl<'a, A, B> Iterator for TupleIterator<'a, A, B>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable + 'a,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable + 'a,
{
    type Item = Option<(A::Type, B::Type)>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let (Some(field_0), Some(field_1)) = (self.field_0_iter.next(), self.field_1_iter.next()) {
            if !self.has_validity {
                Some(Some((
                    A::arrow_deserialize_internal(field_0),
                    B::arrow_deserialize_internal(field_1),
                )))
            } else {
                let is_valid = self.validity_iter.next();
                is_valid.map(|x| {
                    if x {
                        Some((
                            A::arrow_deserialize_internal(field_0),
                            B::arrow_deserialize_internal(field_1),
                        ))
                    } else {
                        None
                    }
                })
            }
        } else {
            None
        }
    }
}

// Implementation of ArrowDeserialize for tuples (A, B)
impl<A, B> ArrowDeserialize for (A, B)
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable,
{
    type ArrayType = TupleArray<A, B>;

    #[inline]
    fn arrow_deserialize(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> Option<Self::Type> {
        v
    }
}

// Implementation for 3-tuples
/// Custom array type for 3-tuples
pub struct TupleArray3<A: ArrowDeserialize, B: ArrowDeserialize, C: ArrowDeserialize> {
    _phantom: std::marker::PhantomData<(A, B, C)>,
}

impl<A, B, C> ArrowArray for TupleArray3<A, B, C>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable + 'static,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable + 'static,
    C: ArrowDeserialize + ArrowField + 'static,
    C::ArrayType: ArrowArrayIterable + 'static,
{
    type BaseArrayType = StructArray;

    #[inline]
    fn iter_from_array_ref(b: &dyn Array) -> <Self as ArrowArrayIterable>::Iter<'_> {
        use arrow::array::Array;
        use core::ops::Deref;

        let arr = b.as_any().downcast_ref::<StructArray>().unwrap();
        let values = arr.columns();
        let validity = arr.nulls();

        TupleIterator3 {
            field_0: <A::ArrayType as ArrowArray>::iter_from_array_ref(values[0].deref()),
            field_1: <B::ArrayType as ArrowArray>::iter_from_array_ref(values[1].deref()),
            field_2: <C::ArrayType as ArrowArray>::iter_from_array_ref(values[2].deref()),
            validity_iter: validity
                .as_ref()
                .map(|x| x.iter())
                .unwrap_or_else(|| arrow::util::bit_iterator::BitIterator::new(&[], 0, 0)),
            has_validity: validity.as_ref().is_some(),
        }
    }
}

impl<A, B, C> ArrowArrayIterable for TupleArray3<A, B, C>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable + 'static,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable + 'static,
    C: ArrowDeserialize + ArrowField + 'static,
    C::ArrayType: ArrowArrayIterable + 'static,
{
    type Item<'a> = Option<(A::Type, B::Type, C::Type)>;
    type Iter<'a> = TupleIterator3<'a, A, B, C>;

    fn iter(&self) -> Self::Iter<'_> {
        unimplemented!("Use iter_from_array_ref");
    }
}

/// Iterator for 3-tuple deserialization
pub struct TupleIterator3<
    'a,
    A: ArrowDeserialize + ArrowField + 'static,
    B: ArrowDeserialize + ArrowField + 'static,
    C: ArrowDeserialize + ArrowField + 'static,
> where
    A::ArrayType: ArrowArrayIterable + 'a,
    B::ArrayType: ArrowArrayIterable + 'a,
    C::ArrayType: ArrowArrayIterable + 'a,
{
    field_0: <A::ArrayType as ArrowArrayIterable>::Iter<'a>,
    field_1: <B::ArrayType as ArrowArrayIterable>::Iter<'a>,
    field_2: <C::ArrayType as ArrowArrayIterable>::Iter<'a>,
    validity_iter: arrow::util::bit_iterator::BitIterator<'a>,
    has_validity: bool,
}

impl<'a, A, B, C> Iterator for TupleIterator3<'a, A, B, C>
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable + 'a,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable + 'a,
    C: ArrowDeserialize + ArrowField + 'static,
    C::ArrayType: ArrowArrayIterable + 'a,
{
    type Item = Option<(A::Type, B::Type, C::Type)>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let field_0 = self.field_0.next();
        let field_1 = self.field_1.next();
        let field_2 = self.field_2.next();

        if let (Some(field_0), Some(field_1), Some(field_2)) = (field_0, field_1, field_2) {
            if !self.has_validity {
                Some(Some((
                    A::arrow_deserialize_internal(field_0),
                    B::arrow_deserialize_internal(field_1),
                    C::arrow_deserialize_internal(field_2),
                )))
            } else {
                let is_valid = self.validity_iter.next();
                is_valid.map(|x| {
                    if x {
                        Some((
                            A::arrow_deserialize_internal(field_0),
                            B::arrow_deserialize_internal(field_1),
                            C::arrow_deserialize_internal(field_2),
                        ))
                    } else {
                        None
                    }
                })
            }
        } else {
            None
        }
    }
}

impl<A, B, C> ArrowDeserialize for (A, B, C)
where
    A: ArrowDeserialize + ArrowField + 'static,
    A::ArrayType: ArrowArrayIterable + 'static,
    B: ArrowDeserialize + ArrowField + 'static,
    B::ArrayType: ArrowArrayIterable + 'static,
    C: ArrowDeserialize + ArrowField + 'static,
    C::ArrayType: ArrowArrayIterable + 'static,
{
    type ArrayType = TupleArray3<A, B, C>;

    #[inline]
    fn arrow_deserialize(v: <Self::ArrayType as ArrowArrayIterable>::Item<'_>) -> Option<Self::Type> {
        v
    }
}

// Note: For now, we only implement up to 3-tuples manually.
// Additional tuple sizes can be added as needed using the same pattern.
