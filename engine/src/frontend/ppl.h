#pragma once
// `--ppl PATH`: perplexity of a text file (see ppl.cpp for the two rules).

#include <string>

class GPU;
class Model;
class Session;
class Tokenizer;
class Adapter;

struct PplResult {
    bool ok = false;
    bool interrupted = false;
    std::string error;
    double ppl = 0.0;
    double nll = 0.0;
    long tokens = 0;          // scored tokens
    long total_tokens = 0;    // expected scored tokens (for the interrupted line)
    int windows = 0;
    int span = 0;
    int stride = 0;
    bool stream = false;
};

int run_ppl(const std::string& path, Model& model, GPU& gpu, Tokenizer& tokenizer,
            const Adapter* adapter = nullptr);
// Same protocol, reusing an existing Session (reset per window).  Used by the
// worker protocol's eval ppl op; `dump_path` may be empty.
PplResult score_ppl(const std::string& path, Model& model, GPU& gpu,
                    Tokenizer& tokenizer, Session& session,
                    const std::string& dump_path);
