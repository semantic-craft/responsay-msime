//! 构建时读取小端序量化参数。模型和代码一起更新，输入时无需打开文件或分配张量。
use super::Model;
const BYTES: &[u8; 128952] = include_bytes!("student.q8");

struct Reader(usize);
impl Reader {
    const fn next<const N: usize>(&mut self) -> [u8; N] {
        let mut v = [0; N];
        let mut i = 0;
        while i < N {
            v[i] = BYTES[self.0];
            self.0 += 1;
            i += 1;
        }
        v
    }
    const fn ids<const N: usize>(&mut self) -> [u16; N] {
        let mut out = [0; N];
        let mut i = 0;
        while i < N {
            out[i] = u16::from_le_bytes(self.next());
            i += 1;
        }
        out
    }

    const fn frequencies(&mut self) -> super::Frequencies {
        assert!(u32::from_le_bytes(self.next()) == u32::from_le_bytes(*b"P16A"));
        assert!(u32::from_le_bytes(self.next()) as usize == super::PAIRS);
        let table = super::Frequencies {
            singles: self.next(),
            offsets: self.ids(),
            followers: self.ids(),
            values: self.next(),
        };
        assert!(table.offsets[0] == 0 && table.offsets[4096] as usize == super::PAIRS);
        let mut i = 0;
        while i < 4096 {
            let start = table.offsets[i] as usize;
            let end = table.offsets[i + 1] as usize;
            assert!(start <= end);
            let mut j = start;
            while j < end {
                let right = table.followers[j];
                assert!(right >= 3 && right < 4096);
                assert!(j == start || table.followers[j - 1] < right);
                j += 1;
            }
            i += 1;
        }
        table
    }
    const fn scalars<const N: usize>(&mut self) -> [f32; N] {
        let mut v = [0.; N];
        let mut i = 0;
        while i < N {
            v[i] = f32::from_le_bytes(self.next());
            i += 1;
        }
        v
    }
    const fn matrix<const N: usize, const M: usize>(&mut self) -> [[i8; N]; M] {
        let mut weights = [[0; N]; M];
        let mut i = 0;
        while i < M {
            let mut j = 0;
            while j < N {
                weights[i][j] = BYTES[self.0] as i8;
                self.0 += 1;
                j += 1;
            }
            i += 1;
        }
        weights
    }
    const fn layer<const N: usize, const M: usize>(&mut self) -> super::Layer<N, M> {
        super::Layer {
            weights: self.matrix(),
            gain: self.scalars(),
            bias: self.scalars(),
        }
    }
}

pub(super) static MODEL: Model = {
    let mut reader = Reader(0);
    let vocab: [u16; 4093] = reader.ids();
    assert!(vocab[0] >= 3);
    let mut i = 0;
    while i < vocab.len() {
        assert!(i == 0 || vocab[i - 1] < vocab[i]);
        i += 1;
    }
    let model = Model {
        vocab,
        embedding: reader.matrix(),
        mean: reader.scalars(),
        scale: reader.scalars(),
        first: reader.layer(),
        second: reader.layer(),
        output: reader.layer(),
        window: reader.layer(),
        projection: reader.layer(),
        frequencies: reader.frequencies(),
    };
    assert!(reader.0 == BYTES.len());
    model
};

#[test]
fn embedded_student_matches_the_evaluated_parameters() {
    use crate::lattice::sentence::asset::{decode_hex_32, sha256_digest};
    assert_eq!(
        sha256_digest(BYTES),
        decode_hex_32(b"ff0069fc9feb5ecc665bb1b565ab6a66716d88b31913e4aad8e46299ccc5dde4")
    );
}
