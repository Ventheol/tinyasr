
use std::env;
use std::fs::File;
use std::io::Read;

use flate2::read::GzDecoder;
use hound;
use tinyasr::{Files, Models, Transcription};

fn decompress(path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let mut decoder = GzDecoder::new(file);
    let mut bytes = Vec::new();

    decoder.read_to_end(&mut bytes)?;

    Ok(bytes)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();

    if args.len() != 3 {
        eprintln!("Usage: cli <audio.wav> <language>");
        eprintln!("Example: cli audio.wav en");
        eprintln!("Supported languages: en, fa");
        std::process::exit(1);
    }

    let audio_path = &args[1];
    let language = &args[2];

    if language != "en" && language != "fa" {
        eprintln!("Unsupported language: {language}");
        eprintln!("Supported languages: en, fa");
        std::process::exit(1);
    }

    // Load multilingual model
    println!("Loading ASR model...");

    let asr = decompress("../models/en-fa.tzf.gz")?;
    let vad = decompress("../models/silero_vad.onnx.gz")?;

    let models = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(|e| format!("Model loading failed: {e}"))?;

    // Read WAV
    let mut reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();

    if spec.channels != 1 || spec.sample_rate != 16000 {
        return Err(
            "Audio must be mono and 16000 Hz".into()
        );
    }

    if spec.sample_format != hound::SampleFormat::Int
        || spec.bits_per_sample != 16
    {
        return Err(
            "Audio must be 16-bit PCM WAV".into()
        );
    }

    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|x| x as f32 / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;

    // Transcribe
    println!("Transcribing in {language}...");

    let mut transcription =
        Transcription::new(&models, language, 4)
            .map_err(|e| format!("Transcription initialization failed: {e}"))?;

    transcription.push(&samples);
    transcription.finish();

    println!("\nRecognized text:");

    for words in transcription {
        for word in words {
            print!(
                "{}{}",
                if word.join { "" } else { " " },
                word.text
            );
        }
    }

    println!();

    Ok(())
}
