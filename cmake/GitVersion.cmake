# Run at build time (cmake -P): writes ${OUT} with the current commit, "-dirty" if the working
# tree has uncommitted code changes. The file is only rewritten when the value changes, so unchanged
# builds don't recompile anything.
execute_process(COMMAND git -C "${SRC}" rev-parse --short=12 HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE rc)
if(NOT rc EQUAL 0 OR commit STREQUAL "")
  set(commit "unknown")
else()
  # Only code counts: results/ and docs/ change on ARC during a campaign without changing a binary.
  # Campaign phase 2 rewrites the generated selector (header + its test cases) before rebuilding: that
  # is recorded as "+sel<md5 of the header>", not "-dirty", so a build is still traceable to exactly
  # one commit plus one trained selector (D-157). Any other uncommitted change makes it "-dirty".
  set(gen ":!results" ":!docs" ":!include/selector_generated.hpp" ":!tests/selector_cases.inc")
  execute_process(COMMAND git -C "${SRC}" status --porcelain --untracked-files=no -- . ${gen}
                  OUTPUT_VARIABLE dirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND git -C "${SRC}" status --porcelain --untracked-files=no -- include/selector_generated.hpp
                  OUTPUT_VARIABLE selchg OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT dirty STREQUAL "")
    set(commit "${commit}-dirty")
  elseif(NOT selchg STREQUAL "")
    file(MD5 "${SRC}/include/selector_generated.hpp" selmd5)
    string(SUBSTRING "${selmd5}" 0 8 selmd5)
    set(commit "${commit}+sel${selmd5}")
  endif()
endif()
set(content "#pragma once\n#define GESPMM_GIT_COMMIT \"${commit}\"\n")
if(EXISTS "${OUT}")
  file(READ "${OUT}" old)
else()
  set(old "")
endif()
if(NOT old STREQUAL content)
  file(WRITE "${OUT}" "${content}")
endif()
