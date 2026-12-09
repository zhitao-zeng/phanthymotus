// Persistent Fun-ASR-MLT-Nano GGML CUDA worker for PhanthyMotus ASR.
// Protocol (JSONL over stdin/stdout):
//   Startup: {"ready":true,"gpu":true,"worker_pid":...,"load_s":...,"n_ctx":...,"threads":...}
//   Request: {"audio":"/path/to/16k_mono.wav","language":"","vocabulary":["..."],"itn":true}
//   Reply:   {"raw_text":"...","decode_s":...,"mel_ms":...,"encode_ms":...,"decode_ms":...,
//             "n_tokens":...,"truncated":false,"hwm_mib":...,"error":""}

#include "transcribe.h"

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

namespace {

std::string json_escape(const char * s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        switch (*p) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (*p < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", *p);
                    out += buf;
                } else {
                    out += static_cast<char>(*p);
                }
                break;
        }
    }
    return out;
}

void skip_ws(const std::string & s, size_t & i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parse_json_string(const std::string & s, size_t & i, std::string & out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            char e = s[i++];
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    if (i + 4 > s.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) {
                        out += static_cast<char>(cp);
                    } else if (cp < 0x800) {
                        out += static_cast<char>(0xC0 | (cp >> 6));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    } else {
                        out += static_cast<char>(0xE0 | (cp >> 12));
                        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            out += c;
        }
    }
    return false;
}

void skip_json_value(const std::string & s, size_t & i);

void skip_json_value(const std::string & s, size_t & i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') {
        std::string tmp;
        parse_json_string(s, i, tmp);
    } else if (s[i] == '{') {
        ++i;
        int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') {
                std::string tmp;
                parse_json_string(s, i, tmp);
            } else {
                if (s[i] == '{') ++depth;
                else if (s[i] == '}') --depth;
                ++i;
            }
        }
    } else if (s[i] == '[') {
        ++i;
        int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') {
                std::string tmp;
                parse_json_string(s, i, tmp);
            } else {
                if (s[i] == '[') ++depth;
                else if (s[i] == ']') --depth;
                ++i;
            }
        }
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
            ++i;
        }
    }
}

struct Request {
    std::string              audio;
    std::string              language;
    std::vector<std::string> vocabulary;
    int                      itn = -1;  // -1=default, 0=off, 1=on
};

bool parse_request(const std::string & line, Request & req) {
    size_t i = 0;
    skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') return false;
    ++i;
    while (i < line.size()) {
        skip_ws(line, i);
        if (i < line.size() && line[i] == '}') return !req.audio.empty();
        std::string key;
        if (!parse_json_string(line, i, key)) return false;
        skip_ws(line, i);
        if (i >= line.size() || line[i] != ':') return false;
        ++i;
        skip_ws(line, i);
        if (key == "audio") {
            if (!parse_json_string(line, i, req.audio)) return false;
        } else if (key == "language") {
            if (i < line.size() && line[i] == '"') {
                parse_json_string(line, i, req.language);
            } else {
                skip_json_value(line, i);
            }
        } else if (key == "itn") {
            if (line.compare(i, 4, "true") == 0) {
                req.itn = 1;
                i += 4;
            } else if (line.compare(i, 5, "false") == 0) {
                req.itn = 0;
                i += 5;
            } else {
                skip_json_value(line, i);
            }
        } else if (key == "vocabulary" && i < line.size() && line[i] == '[') {
            ++i;
            while (i < line.size()) {
                skip_ws(line, i);
                if (i < line.size() && line[i] == ']') {
                    ++i;
                    break;
                }
                std::string term;
                if (!parse_json_string(line, i, term)) return false;
                if (!term.empty()) req.vocabulary.push_back(std::move(term));
                skip_ws(line, i);
                if (i < line.size() && line[i] == ',') ++i;
            }
        } else {
            skip_json_value(line, i);
        }
        skip_ws(line, i);
        if (i < line.size() && line[i] == ',') ++i;
    }
    return !req.audio.empty();
}

bool load_wav_16k_mono(const std::string & path, std::vector<float> & pcm, std::string & err) {
    unsigned int channels = 0;
    unsigned int rate     = 0;
    drwav_uint64 frames   = 0;
    float * data = drwav_open_file_and_read_pcm_frames_f32(path.c_str(), &channels, &rate, &frames, nullptr);
    if (!data) {
        err = "failed to read wav: " + path;
        return false;
    }
    if (rate != 16000) {
        drwav_free(data, nullptr);
        err = "expected 16kHz wav, got " + std::to_string(rate);
        return false;
    }
    if (frames == 0) {
        drwav_free(data, nullptr);
        pcm.clear();
        return true;
    }
    pcm.resize(static_cast<size_t>(frames));
    if (channels <= 1) {
        std::memcpy(pcm.data(), data, static_cast<size_t>(frames) * sizeof(float));
    } else {
        for (drwav_uint64 k = 0; k < frames; ++k) {
            float acc = 0.0f;
            for (unsigned int c = 0; c < channels; ++c) {
                acc += data[k * channels + c];
            }
            pcm[static_cast<size_t>(k)] = acc / static_cast<float>(channels);
        }
    }
    drwav_free(data, nullptr);
    return true;
}

double hwm_mib() {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
}

}  // namespace

int main(int argc, char ** argv) {
    // Default to CUDA lazy module loading to save ~1.5 GiB on Jetson unified memory.
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [--n-ctx N] [--threads N] [--backend cuda|cpu]\n", argv[0]);
        return 2;
    }

    std::string model_path = argv[1];
    int32_t     n_ctx      = 2048;
    int         n_threads  = 2;
    std::string backend    = "cuda";

    if (const char * v = std::getenv("FUNASR_N_CTX"); v && v[0]) n_ctx = std::atoi(v);
    if (const char * v = std::getenv("FUNASR_THREADS"); v && v[0]) n_threads = std::atoi(v);
    if (const char * v = std::getenv("FUNASR_BACKEND"); v && v[0]) backend = v;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            backend = argv[++i];
        }
    }

    const auto t_load0 = Clock::now();

    struct transcribe_model_load_params lp;
    transcribe_model_load_params_init(&lp);
    lp.backend = (backend == "cpu") ? TRANSCRIBE_BACKEND_CPU : TRANSCRIBE_BACKEND_CUDA;

    struct transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads = n_threads;
    sp.n_ctx     = n_ctx;

    struct transcribe_session * session = nullptr;
    transcribe_status st = transcribe_open(model_path.c_str(), &lp, &sp, &session);
    if (st != TRANSCRIBE_OK || !session) {
        std::printf("{\"ready\":false,\"gpu\":false,\"error\":\"%s\"}\n",
                    json_escape(transcribe_status_string(st)).c_str());
        std::fflush(stdout);
        return 3;
    }

    const double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    const bool is_gpu = (lp.backend == TRANSCRIBE_BACKEND_CUDA);
    std::printf(
        "{\"ready\":true,\"gpu\":%s,\"worker_pid\":%d,\"load_s\":%.4f,\"n_ctx\":%d,\"threads\":%d,\"hwm_mib\":%.1f}\n",
        is_gpu ? "true" : "false", static_cast<int>(getpid()), load_s, n_ctx, n_threads, hwm_mib());
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        Request req;
        if (!parse_request(line, req)) {
            std::printf("{\"raw_text\":\"\",\"error\":\"invalid json request\",\"worker_pid\":%d}\n",
                        static_cast<int>(getpid()));
            std::fflush(stdout);
            continue;
        }

        std::vector<float> pcm;
        std::string        wav_err;
        if (!load_wav_16k_mono(req.audio, pcm, wav_err)) {
            std::printf("{\"raw_text\":\"\",\"error\":\"%s\",\"worker_pid\":%d}\n",
                        json_escape(wav_err.c_str()).c_str(), static_cast<int>(getpid()));
            std::fflush(stdout);
            continue;
        }
        if (pcm.empty()) {
            std::printf("{\"raw_text\":\"\",\"decode_s\":0.0,\"mel_ms\":0.0,\"encode_ms\":0.0,\"decode_ms\":0.0,"
                        "\"n_tokens\":0,\"truncated\":false,\"hwm_mib\":%.1f,\"error\":\"\"}\n",
                        hwm_mib());
            std::fflush(stdout);
            continue;
        }

        struct transcribe_run_params rp;
        transcribe_run_params_init(&rp);
        if (!req.language.empty() && req.language != "auto") {
            rp.language = req.language.c_str();
        }
        if (req.itn == 0) {
            rp.itn = TRANSCRIBE_ITN_MODE_OFF;
        } else if (req.itn == 1) {
            rp.itn = TRANSCRIBE_ITN_MODE_ON;
        }
        std::vector<const char *> vocab_ptrs;
        if (!req.vocabulary.empty()) {
            vocab_ptrs.reserve(req.vocabulary.size());
            for (const auto & term : req.vocabulary) {
                vocab_ptrs.push_back(term.c_str());
            }
            rp.vocabulary   = vocab_ptrs.data();
            rp.n_vocabulary = static_cast<int32_t>(vocab_ptrs.size());
        }

        const auto t0 = Clock::now();
        transcribe_status r_st = transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), &rp);
        const double decode_s = std::chrono::duration<double>(Clock::now() - t0).count();

        const bool ok_or_partial =
            (r_st == TRANSCRIBE_OK || r_st == TRANSCRIBE_ERR_OUTPUT_TRUNCATED ||
             r_st == TRANSCRIBE_ERR_OUTPUT_REPETITION);

        std::string text;
        std::string err_str;
        bool        truncated = false;
        int         n_tokens  = 0;
        float       mel_ms    = 0.0f;
        float       encode_ms = 0.0f;
        float       decode_ms = 0.0f;

        if (ok_or_partial) {
            const char * t = transcribe_full_text(session);
            if (t) text = t;
            truncated = (r_st != TRANSCRIBE_OK) || transcribe_was_truncated(session);
            n_tokens  = transcribe_n_tokens(session);
            struct transcribe_timings tm;
            transcribe_timings_init(&tm);
            if (transcribe_get_timings(session, &tm) == TRANSCRIBE_OK) {
                mel_ms    = tm.mel_ms;
                encode_ms = tm.encode_ms;
                decode_ms = tm.decode_ms;
            }
        } else {
            err_str = transcribe_status_string(r_st);
        }

        std::printf(
            "{\"raw_text\":\"%s\",\"decode_s\":%.4f,\"mel_ms\":%.2f,\"encode_ms\":%.2f,\"decode_ms\":%.2f,"
            "\"n_tokens\":%d,\"truncated\":%s,\"hwm_mib\":%.1f,\"worker_pid\":%d,\"error\":\"%s\"}\n",
            json_escape(text.c_str()).c_str(), decode_s, mel_ms, encode_ms, decode_ms,
            n_tokens, truncated ? "true" : "false", hwm_mib(), static_cast<int>(getpid()),
            json_escape(err_str.c_str()).c_str());
        std::fflush(stdout);
    }

    transcribe_close(session);
    return 0;
}
