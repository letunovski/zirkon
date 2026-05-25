use memmap2::Mmap;
use std::fs::File;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
    Bf16,
    Mxfp4,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        use GgmlType::*;
        match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            25 => Iq1M,
            30 => Bf16,
            39 => Mxfp4,
            other => Other(other),
        }
    }

    pub fn block_shape(self) -> Option<(usize, usize)> {
        use GgmlType::*;
        Some(match self {
            F32 => (1, 4),
            F16 => (1, 2),
            Bf16 => (1, 2),
            Q4_0 => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q8_1 => (32, 40),
            Q2K => (256, 84),
            Q3K => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            Iq2Xxs => (256, 66),
            Iq2Xs => (256, 74),
            Iq3Xxs => (256, 98),
            Iq1S => (256, 50),
            Iq4Nl => (32, 18),
            Iq3S => (256, 110),
            Iq2S => (256, 82),
            Iq4Xs => (256, 136),
            Iq1M => (256, 56),
            Mxfp4 => (32, 17),
            Other(_) => return None,
        })
    }

    pub fn name(self) -> String {
        format!("{self:?}")
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr(Vec<Value>),
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        out
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn read_u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn read_u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn read_i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn read_i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn read_string(&mut self) -> String {
        let len = self.read_u64() as usize;
        String::from_utf8_lossy(self.take(len)).into_owned()
    }
    fn read_value(&mut self, ty: u32) -> Value {
        match ty {
            0 => Value::U8(self.u8()),
            1 => Value::I8(self.u8() as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2).try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.take(2).try_into().unwrap())),
            4 => Value::U32(self.read_u32()),
            5 => Value::I32(self.read_i32()),
            6 => Value::F32(f32::from_le_bytes(self.take(4).try_into().unwrap())),
            7 => Value::Bool(self.u8() != 0),
            8 => Value::Str(self.read_string()),
            9 => Value::Arr(self.read_array()),
            10 => Value::U64(self.read_u64()),
            11 => Value::I64(self.read_i64()),
            12 => Value::F64(f64::from_le_bytes(self.take(8).try_into().unwrap())),
            other => panic!("unknown metadata value type {other}"),
        }
    }
    fn read_array(&mut self) -> Vec<Value> {
        let elem_ty = self.read_u32();
        let len = self.read_u64() as usize;
        let mut out = Vec::with_capacity(len.min(1 << 20));
        for _ in 0..len {
            out.push(self.read_value(elem_ty));
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,

    pub shard: u32,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn byte_len(&self) -> Option<u64> {
        let (bs, ts) = self.ty.block_shape()?;
        let n = self.n_elements();
        if n % bs as u64 != 0 {
            return None;
        }
        Some(n / bs as u64 * ts as u64)
    }
}

pub struct GgufFile {
    pub mmap: Mmap,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data_start: usize,
    pub alignment: usize,
}

impl GgufFile {
    pub fn open(path: &str) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(mmap)
    }

    pub fn parse(mmap: Mmap) -> std::io::Result<Self> {
        let buf = &mmap[..];
        let mut r = Reader { buf, pos: 0 };
        if r.take(4) != b"GGUF" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a GGUF file",
            ));
        }
        let version = r.read_u32();
        if version < 2 || version > 3 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version}"),
            ));
        }
        let tensor_count = r.read_u64();
        let kv_count = r.read_u64();

        let mut metadata = Vec::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = r.read_string();
            let ty = r.read_u32();
            let val = r.read_value(ty);
            metadata.push((key, val));
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.read_string();
            let nd = r.read_u32() as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.read_u64());
            }
            let ty = GgmlType::from_u32(r.read_u32());
            let offset = r.read_u64();
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
                shard: 0,
            });
        }

        let alignment = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| match v {
                Value::U32(a) => Some(*a as usize),
                Value::U64(a) => Some(*a as usize),
                _ => None,
            })
            .unwrap_or(32);

        let data_start = r.pos.div_ceil(alignment) * alignment;

        Ok(GgufFile {
            mmap,
            metadata,
            tensors,
            data_start,
            alignment,
        })
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.iter().find(|(k, _)| k == key).and_then(|(_, v)| {
            if let Value::Str(s) = v {
                Some(s.as_str())
            } else {
                None
            }
        })
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.metadata.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            Value::U32(x) => Some(*x),
            Value::U64(x) => Some(*x as u32),
            Value::I32(x) => Some(*x as u32),
            _ => None,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_data(&self, t: &TensorInfo) -> Option<&[u8]> {
        let len = t.byte_len()? as usize;
        let start = self.data_start + t.offset as usize;
        Some(&self.mmap[start..start + len])
    }
}
