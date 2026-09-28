# Run at build time (cmake -P): writes ${OUT} with the current commit, "-dirty" if the working
# tree has uncommitted code changes. The file is only rewritten when the value changes, so unchanged
# builds don't recompile anything.
execute_process(COMMAND git -C "${SRC}" rev-parse --short=12 HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE rc)
if(NOT rc EQUAL 0 OR commit STREQUAL "")
  set(commit "unknown")
else()
  # Only code counts: results/ and docs/ change on ARC during a campaign without changing a binary.
  execute_process(COMMAND git -C "${SRC}" status --porcelain --untracked-files=no -- . ":!results" ":!docs"
                  OUTPUT_VARIABLE dirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT dirty STREQUAL "")
    set(commit "${commit}-dirty")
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
