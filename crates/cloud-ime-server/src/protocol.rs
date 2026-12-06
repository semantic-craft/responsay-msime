use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Default, Deserialize, Hash, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Scheme {
    #[default]
    Quanpin,
    Shuangpin,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub pinyin: String,
    pub raw: String,
    #[serde(default)]
    pub scheme: Scheme,
    #[serde(default)]
    pub segments: Vec<String>,
    #[serde(default = "default_limit")]
    pub limit: u64,
    #[serde(default)]
    pub context: String,
    pub client_req: Option<String>,
}
fn default_limit() -> u64 {
    8
}
#[derive(Debug, thiserror::Error)]
#[error("invalid_request")]
pub struct InvalidRequest;
pub fn printable(value: &str, maximum: usize) -> bool {
    !value.is_empty() && value.len() <= maximum && value.bytes().all(|b| (32..=126).contains(&b))
}
impl Query {
    pub fn validate(mut self) -> Result<Self, InvalidRequest> {
        if !printable(&self.pinyin, 128)
            || self.pinyin.trim().is_empty()
            || !printable(&self.raw, 128)
            || self.segments.len() > 128
            || self.segments.iter().any(|s| !printable(s, 128))
            || self.segments.iter().map(String::len).sum::<usize>() > 256
            || self.context.chars().any(char::is_control)
            || self.client_req.as_ref().is_some_and(|s| !printable(s, 128))
        {
            return Err(InvalidRequest);
        }
        self.limit = self.limit.clamp(1, 16);
        let start = self
            .context
            .char_indices()
            .rev()
            .nth(63)
            .map_or(0, |(i, _)| i);
        self.context.drain(..start);
        Ok(self)
    }
}
#[derive(Clone, Serialize)]
pub struct Candidate {
    pub text: String,
    pub pinyin: String,
    pub score: i64,
}
impl Candidate {
    pub fn valid(&self) -> bool {
        [&self.text, &self.pinyin]
            .iter()
            .all(|s| !s.is_empty() && !s.chars().any(char::is_control))
    }
}
#[derive(Serialize)]
pub struct Answer {
    pub candidates: Vec<Candidate>,
    pub latency_ms: f64,
    pub source: &'static str,
    pub cache_hit: bool,
}
#[derive(Serialize)]
pub struct Health {
    pub status: &'static str,
    pub lexicon_loaded: bool,
    pub reranker_mode: &'static str,
    pub trending_terms_count: usize,
    pub cache_entries: usize,
    pub pool_size: usize,
    pub requests_total: u64,
    pub latency_p50_ms: f64,
    pub latency_p95_ms: f64,
}
pub fn token_digest(token: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(token).into()
}
pub fn authorized(expected: &[u8; 32], supplied: &[u8]) -> bool {
    let supplied = token_digest(supplied);
    // 摘要固定 32 字节；black_box 防止优化器把 XOR 归约改写成提前退出的比较。
    let difference = expected
        .iter()
        .zip(supplied)
        .fold(0_u8, |difference, (a, b)| {
            std::hint::black_box(difference | (a ^ b))
        });
    std::hint::black_box(difference) == 0
}
