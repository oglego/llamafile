#-*-mode:makefile-gmake;indent-tabs-mode:t;tab-width:8;coding:utf-8-*-┐
#── vi: set noet ft=make ts=8 sw=8 fenc=utf-8 :vi ────────────────────┘
#
# Copyright 2026 Mozilla.ai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# BUILD.mk for voicefile (speech-to-speech server with embedded Voice UI)
#

PKGS += VOICEFILE

VOICEFILE_CPPFLAGS := \
	-iquote . \
	-iquote voicefile \
	-iquote llamafile \
	-iquote llama.cpp/include \
	-iquote llama.cpp/ggml/include \
	-iquote llama.cpp/common \
	-DCOSMOCC=1 \
	-DGGML_USE_LLAMAFILE

o/$(MODE)/voicefile/main.o: voicefile/main.cpp voicefile/voice_ui.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(VOICEFILE_CPPFLAGS) -c -o $@ $<

o/$(MODE)/voicefile/voicefile: \
		o/$(MODE)/voicefile/main.o \
		o/$(MODE)/llamafile/server.cpp.o \
		$(LLAMAFILE_OBJS) \
		$(LLAMAFILE_DEPS)
	@mkdir -p $(@D)
	$(CXX) $(LDFLAGS) -o $@ $(filter %.o %.a,$^) $(LDLIBS)

.PHONY: o/$(MODE)/voicefile
o/$(MODE)/voicefile: o/$(MODE)/voicefile/voicefile
