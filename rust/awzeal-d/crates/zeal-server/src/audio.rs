//! Native Whisper log-mel audio decoding, resampling, Slaney mel filterbank,
//! and multimodal audio prefill planning for `awzeal-d`.

use std::sync::OnceLock;

use base64::Engine as _;
use serde_json::Value;

pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_CHUNK_FRAMES: usize = 3000;
pub const MAX_AUDIO_SECONDS: usize = 300;
pub const MAX_AUDIO_SAMPLES: usize = (WHISPER_SAMPLE_RATE as usize) * MAX_AUDIO_SECONDS;
pub const MAX_MEL_FRAMES: usize = 30_000;

#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub n_mels: usize,
    pub downsample: usize,
    pub d_out: usize,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            n_mels: 80,
            downsample: 4,
            d_out: 2048,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RawAudioClip {
    pub mel_f32: Vec<f32>,
    pub n_mels: i32,
    pub n_frames: i32,
    pub n_toks_exp: usize,
}

#[derive(Debug, Clone)]
pub struct AudioPrefillData {
    pub raw_clips: Vec<RawAudioClip>,
    pub aud_embd: Vec<f32>,
    pub encoded: bool,
}

impl Default for AudioPrefillData {
    fn default() -> Self {
        Self {
            raw_clips: Vec::new(),
            aud_embd: Vec::new(),
            encoded: false,
        }
    }
}

/// Detect whether an OpenAI chat message contains an `input_audio` part.
pub fn message_contains_audio_input(msg: &Value) -> bool {
    let Some(parts) = msg.get("content").and_then(Value::as_array) else {
        return false;
    };
    for part in parts {
        if let Some(obj) = part.as_object() {
            let pt = obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if matches!(pt.as_str(), "input_audio" | "audio")
                || obj.contains_key("input_audio")
                || obj.contains_key("audio")
            {
                return true;
            }
        }
    }
    false
}

/// Exact Whisper encoder + AudioProjector token count matching `awzeal_audio_encode_mel`.
pub fn expected_audio_tokens(n_frames: usize, downsample_factor: usize) -> usize {
    let k = downsample_factor.max(1);
    let mut total = 0usize;
    let mut off = 0usize;
    while off < n_frames {
        let c_len = (n_frames - off).min(WHISPER_CHUNK_FRAMES);
        let c_len_pad = if (c_len & 1) == 1 && c_len + 1 <= WHISPER_CHUNK_FRAMES {
            c_len + 1
        } else {
            c_len
        };
        let t_enc = (c_len_pad + 1) / 2;
        total += (t_enc + k - 1) / k;
        off += c_len;
    }
    total
}

fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn read_i16_le(b: &[u8]) -> i16 {
    i16::from_le_bytes([b[0], b[1]])
}

fn read_i32_le(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn downmix_mono(samples: Vec<f32>, channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples;
    }
    let nf = samples.len() / channels;
    let mut mono = Vec::with_capacity(nf);
    let inv = 1.0f32 / (channels as f32);
    for f in 0..nf {
        let mut s = 0.0f32;
        let base = f * channels;
        for c in 0..channels {
            s += samples[base + c];
        }
        mono.push(s * inv);
    }
    mono
}

fn decode_wav_bytes(data: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("invalid WAV header: expected RIFF/WAVE".into());
    }
    let mut fmt_tag: Option<u16> = None;
    let mut nch: u16 = 1;
    let mut sr: u32 = 0;
    let mut bits_per_sample: u16 = 16;
    let mut data_chunk: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let cid = &data[pos..pos + 4];
        let csz = read_u32_le(&data[pos + 4..pos + 8]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(csz).min(data.len());
        if cid == b"fmt " {
            if body_end - body_start < 16 {
                return Err("corrupt WAV fmt chunk".into());
            }
            fmt_tag = Some(read_u16_le(&data[body_start..body_start + 2]));
            nch = read_u16_le(&data[body_start + 2..body_start + 4]);
            sr = read_u32_le(&data[body_start + 4..body_start + 8]);
            bits_per_sample = read_u16_le(&data[body_start + 14..body_start + 16]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): inspect subformat GUID first 2 bytes if >= 40 bytes
            if fmt_tag == Some(0xFFFE) && body_end - body_start >= 26 {
                fmt_tag = Some(read_u16_le(&data[body_start + 24..body_start + 26]));
            }
        } else if cid == b"data" {
            data_chunk = Some(&data[body_start..body_end]);
            break;
        }
        let step = csz.saturating_add(csz & 1);
        pos = body_start.saturating_add(step);
    }

    let tag = fmt_tag.ok_or_else(|| "WAV missing fmt chunk".to_string())?;
    let raw = data_chunk.ok_or_else(|| "WAV missing data chunk".to_string())?;
    if nch == 0 || sr == 0 {
        return Err("invalid WAV sample_rate or channel count".into());
    }

    let samples: Vec<f32> = match (tag, bits_per_sample) {
        (3, 32) => {
            let n = raw.len() / 4;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(read_f32_le(&raw[i * 4..i * 4 + 4]));
            }
            out
        }
        (1, 8) => raw.iter().map(|&u| (u as f32 - 128.0) / 128.0).collect(),
        (1, 16) => {
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(read_i16_le(&raw[i * 2..i * 2 + 2]) as f32 / 32768.0);
            }
            out
        }
        (1, 24) => {
            let n = raw.len() / 3;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let b0 = raw[i * 3] as i32;
                let b1 = raw[i * 3 + 1] as i32;
                let b2 = raw[i * 3 + 2] as i32;
                let mut v = b0 | (b1 << 8) | (b2 << 16);
                if (v & 0x800000) != 0 {
                    v -= 0x1000000;
                }
                out.push(v as f32 / 8388608.0);
            }
            out
        }
        (1, 32) => {
            let n = raw.len() / 4;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(read_i32_le(&raw[i * 4..i * 4 + 4]) as f32 / 2147483648.0);
            }
            out
        }
        _ => {
            return Err(format!(
                "unsupported WAV format tag={tag} bits_per_sample={bits_per_sample}"
            ));
        }
    };

    Ok((sr, downmix_mono(samples, nch as usize)))
}

fn resample_linear_16k(samples: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == WHISPER_SAMPLE_RATE || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = (src_rate as f64) / (WHISPER_SAMPLE_RATE as f64);
    let out_len = (((samples.len() as f64) * (WHISPER_SAMPLE_RATE as f64)) / (src_rate as f64))
        .round()
        .max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = samples.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(last);
        let frac = (pos - (idx as f64)) as f32;
        let s0 = samples[idx];
        let s1 = if idx + 1 < samples.len() {
            samples[idx + 1]
        } else {
            s0
        };
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz.max(1e-12) / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

fn build_slaney_mel_filters(n_mels: usize) -> Vec<f32> {
    let n_freqs = WHISPER_N_FFT / 2 + 1;
    let max_hz = (WHISPER_SAMPLE_RATE as f64) / 2.0;
    let mut fft_freqs = Vec::with_capacity(n_freqs);
    for k in 0..n_freqs {
        fft_freqs.push(max_hz * (k as f64) / ((n_freqs - 1) as f64));
    }
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(max_hz);
    let mut hz_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..=(n_mels + 1) {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
        hz_pts.push(mel_to_hz_slaney(m));
    }

    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for i in 0..n_mels {
        let f_lo = hz_pts[i];
        let f_mid = hz_pts[i + 1];
        let f_hi = hz_pts[i + 2];
        let d_lo = (f_mid - f_lo).max(1e-12);
        let d_hi = (f_hi - f_mid).max(1e-12);
        let enorm = 2.0 / (f_hi - f_lo).max(1e-12);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_lo) / d_lo;
            let upper = (f_hi - f) / d_hi;
            let w = lower.min(upper).max(0.0) * enorm;
            weights[i * n_freqs + k] = w as f32;
        }
    }
    weights
}

struct DftTables {
    cos: Vec<f32>, // [n_freqs * n_fft] windowed
    sin: Vec<f32>, // [n_freqs * n_fft] windowed
}

fn dft_tables() -> &'static DftTables {
    static DFT: OnceLock<DftTables> = OnceLock::new();
    DFT.get_or_init(|| {
        let n_fft = WHISPER_N_FFT;
        let n_freqs = n_fft / 2 + 1;
        let mut cos = vec![0.0f32; n_freqs * n_fft];
        let mut sin = vec![0.0f32; n_freqs * n_fft];
        let two_pi = std::f64::consts::PI * 2.0;
        let mut hann = vec![0.0f64; n_fft];
        for (t, h) in hann.iter_mut().enumerate() {
            *h = 0.5 * (1.0 - (two_pi * (t as f64) / (n_fft as f64)).cos());
        }
        for k in 0..n_freqs {
            let ang_step = two_pi * (k as f64) / (n_fft as f64);
            for t in 0..n_fft {
                let w = hann[t];
                let ang = ang_step * (t as f64);
                cos[k * n_fft + t] = (w * ang.cos()) as f32;
                sin[k * n_fft + t] = (-w * ang.sin()) as f32;
            }
        }
        DftTables { cos, sin }
    })
}

fn mel_filters(n_mels: usize) -> Vec<f32> {
    static MEL80: OnceLock<Vec<f32>> = OnceLock::new();
    static MEL128: OnceLock<Vec<f32>> = OnceLock::new();
    match n_mels {
        80 => MEL80.get_or_init(|| build_slaney_mel_filters(80)).clone(),
        128 => MEL128.get_or_init(|| build_slaney_mel_filters(128)).clone(),
        other => build_slaney_mel_filters(other),
    }
}

/// Compute Whisper log-mel spectrogram `[n_mels, n_frames]` (row-major `f32`) from 16 kHz mono PCM.
pub fn compute_whisper_log_mel(samples_16k: &[f32], n_mels: usize) -> Result<(Vec<f32>, usize), String> {
    if samples_16k.is_empty() {
        return Err("audio clip is empty".into());
    }
    if samples_16k.len() > MAX_AUDIO_SAMPLES {
        return Err(format!(
            "audio duration exceeds maximum {} seconds ({} samples > {})",
            MAX_AUDIO_SECONDS,
            samples_16k.len(),
            MAX_AUDIO_SAMPLES
        ));
    }

    let n_frames = ((samples_16k.len() + WHISPER_HOP_LENGTH - 1) / WHISPER_HOP_LENGTH).max(1);
    if n_frames > MAX_MEL_FRAMES {
        return Err(format!(
            "audio exceeds maximum {MAX_MEL_FRAMES} mel frames (got {n_frames})"
        ));
    }
    let target_samples = n_frames * WHISPER_HOP_LENGTH;
    let mut wav = Vec::with_capacity(target_samples);
    wav.extend_from_slice(samples_16k);
    if wav.len() < target_samples {
        wav.resize(target_samples, 0.0);
    }

    // Reflect pad by n_fft / 2 = 200 on both ends
    let pad = WHISPER_N_FFT / 2;
    let mut padded = Vec::with_capacity(wav.len() + 2 * pad);
    if wav.len() > pad {
        for i in (1..=pad).rev() {
            padded.push(wav[i]);
        }
        padded.extend_from_slice(&wav);
        let tail = wav.len() - 1;
        for i in 1..=pad {
            padded.push(wav[tail - i]);
        }
    } else {
        padded.resize(pad, 0.0);
        padded.extend_from_slice(&wav);
        padded.resize(padded.len() + pad, 0.0);
    }

    let dft = dft_tables();
    let fb = mel_filters(n_mels);
    let n_freqs = WHISPER_N_FFT / 2 + 1;
    let mut mel = vec![0.0f32; n_mels * n_frames];
    let mut mag = vec![0.0f32; n_freqs];

    let mut max_log = f32::NEG_INFINITY;
    for t in 0..n_frames {
        let frame = &padded[t * WHISPER_HOP_LENGTH..t * WHISPER_HOP_LENGTH + WHISPER_N_FFT];
        for k in 0..n_freqs {
            let c_row = &dft.cos[k * WHISPER_N_FFT..(k + 1) * WHISPER_N_FFT];
            let s_row = &dft.sin[k * WHISPER_N_FFT..(k + 1) * WHISPER_N_FFT];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for i in 0..WHISPER_N_FFT {
                let x = frame[i];
                re += x * c_row[i];
                im += x * s_row[i];
            }
            mag[k] = re * re + im * im;
        }
        for m in 0..n_mels {
            let f_row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let mut e = 0.0f32;
            for k in 0..n_freqs {
                e += f_row[k] * mag[k];
            }
            let lv = e.max(1e-10).log10();
            if lv > max_log {
                max_log = lv;
            }
            mel[m * n_frames + t] = lv;
        }
    }

    let floor_log = max_log - 8.0;
    for v in &mut mel {
        *v = (v.max(floor_log) + 4.0) / 4.0;
    }

    Ok((mel, n_frames))
}

/// Decode an OpenAI `input_audio` part into a Whisper log-mel spectrogram (`RawAudioClip`).
pub fn decode_input_audio_part(part: &Value, cfg: &AudioConfig) -> Result<RawAudioClip, String> {
    let obj = part
        .as_object()
        .ok_or_else(|| "audio content part must be a JSON object".to_string())?;
    let inner = obj
        .get("input_audio")
        .or_else(|| obj.get("audio"))
        .and_then(Value::as_object)
        .unwrap_or(obj);

    if let Some(url) = inner.get("url").and_then(Value::as_str) {
        let u = url.trim();
        if u.starts_with("http://") || u.starts_with("https://") {
            return Err(
                "remote http(s) audio URLs are rejected; provide base64 WAV or PCM16 data".into(),
            );
        }
    }

    let raw_data = inner
        .get("data")
        .and_then(Value::as_str)
        .ok_or_else(|| "input_audio.data base64 string is required".to_string())?;
    let trimmed = raw_data.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "remote http(s) audio URLs are rejected; provide base64 WAV or PCM16 data".into(),
        );
    }

    let b64_payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err("invalid data:audio URI".into());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err("data:audio URI must be base64 encoded".into());
        }
        payload.trim()
    } else {
        trimmed
    };

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64_payload)
        .map_err(|e| format!("invalid base64 audio payload: {e}"))?;
    if bytes.is_empty() {
        return Err("decoded audio payload is empty".into());
    }

    let fmt = inner
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("wav")
        .trim()
        .to_ascii_lowercase();
    let default_sr = inner
        .get("sample_rate")
        .and_then(Value::as_u64)
        .unwrap_or(WHISPER_SAMPLE_RATE as u64) as u32;
    let default_ch = inner
        .get("channels")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;

    let (src_sr, mono) = match fmt.as_str() {
        "wav" => decode_wav_bytes(&bytes)?,
        "pcm16" | "pcm" => {
            if bytes.len() % 2 != 0 {
                return Err("pcm16 audio payload byte length must be even".into());
            }
            if default_sr == 0 {
                return Err("invalid pcm16 sample_rate=0".into());
            }
            let n = bytes.len() / 2;
            let mut s = Vec::with_capacity(n);
            for i in 0..n {
                s.push(read_i16_le(&bytes[i * 2..i * 2 + 2]) as f32 / 32768.0);
            }
            (default_sr, downmix_mono(s, default_ch))
        }
        other => {
            return Err(format!(
                "unsupported input_audio.format {other:?}; expected \"wav\" or \"pcm16\""
            ));
        }
    };

    let samples_16k = resample_linear_16k(&mono, src_sr);
    let (mel_f32, n_frames) = compute_whisper_log_mel(&samples_16k, cfg.n_mels)?;
    let n_toks_exp = expected_audio_tokens(n_frames, cfg.downsample);

    Ok(RawAudioClip {
        mel_f32,
        n_mels: cfg.n_mels as i32,
        n_frames: n_frames as i32,
        n_toks_exp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav_pcm16(sr: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let byte_rate = sr * (channels as u32) * 2;
        let block_align = channels * 2;
        let mut out = Vec::with_capacity(44 + samples.len() * 2);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_decode_resample_and_mel_shapes() {
        // 1.0 second stereo sine at 8 kHz -> resampled to 16 kHz -> 100 mel frames -> 13 tokens
        let sr = 8000u32;
        let n = sr as usize;
        let mut stereo = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i as f64) * 440.0 * 2.0 * std::f64::consts::PI / (sr as f64)).sin()
                * 12000.0) as i16;
            stereo.push(v);
            stereo.push(v);
        }
        let wav = make_wav_pcm16(sr, 2, &stereo);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
        let part = serde_json::json!({
            "type": "input_audio",
            "input_audio": {
                "data": format!("data:audio/wav;base64,{b64}"),
                "format": "wav"
            }
        });
        let clip = decode_input_audio_part(&part, &AudioConfig::default()).expect("decode");
        assert_eq!(clip.n_mels, 80);
        assert_eq!(clip.n_frames, 100);
        assert_eq!(clip.mel_f32.len(), 80 * 100);
        assert_eq!(clip.n_toks_exp, 13);
        assert!(clip.mel_f32.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_remote_url_and_bad_format_and_overlong() {
        let cfg = AudioConfig::default();
        let url_part = serde_json::json!({
            "type": "input_audio",
            "input_audio": { "data": "https://example.com/clip.wav", "format": "wav" }
        });
        assert!(decode_input_audio_part(&url_part, &cfg).is_err());

        let mp3_part = serde_json::json!({
            "type": "input_audio",
            "input_audio": { "data": "AAAA", "format": "mp3" }
        });
        assert!(decode_input_audio_part(&mp3_part, &cfg).is_err());

        // > 300s rejected
        let overlong = vec![0.0f32; MAX_AUDIO_SAMPLES + 1];
        assert!(compute_whisper_log_mel(&overlong, 80).is_err());
    }

    #[test]
    fn expected_tokens_matches_chunked_3000_frames() {
        // 3200 frames = chunk0(3000 -> 1500 enc -> 375 tok) + chunk1(200 -> 100 enc -> 25 tok) = 400
        assert_eq!(expected_audio_tokens(3200, 4), 400);
        // Odd tail frame: 3001 -> chunk0(3000 -> 375) + chunk1(1 -> padded 2 -> 1 enc -> 1 tok) = 376
        assert_eq!(expected_audio_tokens(3001, 4), 376);
    }
}
