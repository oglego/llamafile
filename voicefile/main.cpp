// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2026 Mozilla.ai
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//
// voicefile - Single-file local speech-to-speech server
//
// Wraps llama.cpp's server (/v1/realtime WebSocket + mtmd audio) with an
// embedded Voice Web UI served at GET /, so any audio-capable GGUF model
// works out of the box for microphone-to-speaker conversation.
//
// Usage:
//   voicefile -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M
//   voicefile -m model.gguf -mm mmproj.gguf
//

#include "args.h"
#include "llamafile.h"
#include "version.h"
#include "voice_ui.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef COSMOCC
#include <cosmo.h>
#endif

extern int server_main(int argc, char **argv,
                       std::function<void(const std::string &)> on_ready,
                       std::function<void(std::function<void()>)> on_shutdown_available);

namespace {

// RAII guard that stages the embedded Voice UI as <tmpdir>/index.html and
// removes it when voicefile exits.
struct VoiceUiDir {
    std::string dir;
    std::string file;

    ~VoiceUiDir() {
        if (!file.empty()) {
            unlink(file.c_str());
        }
        if (!dir.empty()) {
            rmdir(dir.c_str());
        }
    }

    bool init() {
        const char *tmp = getenv("TMPDIR");
        if (!tmp || !*tmp) {
            tmp = "/tmp";
        }
        std::string tmpl = std::string(tmp);
        if (tmpl.back() != '/') {
            tmpl.push_back('/');
        }
        tmpl += "voicefile-XXXXXX";

        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char *created = mkdtemp(buf.data());
        if (!created) {
            perror("voicefile: mkdtemp");
            return false;
        }
        dir = created;
        file = dir + "/index.html";

        FILE *f = fopen(file.c_str(), "wb");
        if (!f) {
            perror("voicefile: fopen index.html");
            return false;
        }
        size_t len = strlen(kVoiceUiHtml);
        size_t written = fwrite(kVoiceUiHtml, 1, len, f);
        fclose(f);
        if (written != len) {
            fprintf(stderr, "voicefile: short write to %s\n", file.c_str());
            return false;
        }
        return true;
    }
};

void print_help() {
    printf("voicefile - local speech-to-speech server (v" LLAMAFILE_VERSION_STRING ")\n"
           "\n"
           "usage: voicefile -m MODEL.gguf -mm MMPROJ.gguf [options]\n"
           "       voicefile -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M [options]\n"
           "\n"
           "Starts an HTTP/WebSocket server with an embedded Voice Web UI at /\n"
           "and an OpenAI Realtime-compatible WebSocket endpoint at /v1/realtime.\n"
           "\n"
           "voicefile-specific options:\n"
           "  --gpu TYPE       GPU backend: auto, apple, amd, nvidia, vulkan, disable\n"
           "  --unsecure       disable pledge()/unveil() sandboxing\n"
           "  --confine-reads  restrict server filesystem reads with unveil()\n"
           "  --version        print version and exit\n"
           "\n"
           "examples:\n"
           "  voicefile -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M\n"
           "  voicefile -m LFM3-Audio-2B-Q4_K_M.gguf -mm mmproj-LFM3-Audio-2B-Q8_0.gguf\n"
           "  voicefile -m model.gguf -mm mmproj.gguf --port 9000\n"
           "\n");
}

std::string to_ws_url(const std::string &http_url) {
    if (http_url.rfind("https://", 0) == 0) {
        return "wss://" + http_url.substr(8) + "/v1/realtime";
    }
    if (http_url.rfind("http://", 0) == 0) {
        return "ws://" + http_url.substr(7) + "/v1/realtime";
    }
    return http_url + "/v1/realtime";
}

}  // namespace

int main(int argc, char **argv) {
#ifdef COSMOCC
    argc = cosmo_args("/zip/.args", &argv);
#endif

    if (llamafile_has(argv, "--version")) {
        puts("voicefile v" LLAMAFILE_VERSION_STRING);
        return 0;
    }

    lf::LlamafileArgs args = lf::parse_llamafile_args(argc, argv);

    if (llamafile_has(argv, "--help") || llamafile_has(argv, "-h")) {
        print_help();
        return server_main(args.llama_argc, args.llama_argv, nullptr, nullptr);
    }

    if (args.model_path.empty() && args.remote_model.empty()) {
        fprintf(stderr, "error: missing required -m MODEL.gguf or -hf REPO\n\n");
        print_help();
        return 1;
    }

    // Stage the embedded Voice UI unless the user supplied --path or --no-ui.
    VoiceUiDir ui_dir;
    bool custom_ui = llamafile_has(argv, "--path") ||
                     llamafile_has(argv, "--no-ui") ||
                     llamafile_has(argv, "--no-webui");

    static char path_flag[] = "--path";
    std::vector<char *> server_argv;
    for (int i = 0; i < args.llama_argc; ++i) {
        server_argv.push_back(args.llama_argv[i]);
    }
    if (!custom_ui) {
        if (!ui_dir.init()) {
            return 1;
        }
        server_argv.push_back(path_flag);
        server_argv.push_back(const_cast<char *>(ui_dir.dir.c_str()));
    }
    server_argv.push_back(nullptr);

    llamafile_has_gpu();

    auto on_ready = [](const std::string &listen_addr) {
        fprintf(stderr,
                "\nvoicefile ready:\n"
                "  Voice UI:  %s\n"
                "  Realtime:  %s\n\n",
                listen_addr.c_str(),
                to_ws_url(listen_addr).c_str());
    };

    return server_main(static_cast<int>(server_argv.size()) - 1,
                       server_argv.data(),
                       on_ready,
                       nullptr);
}
