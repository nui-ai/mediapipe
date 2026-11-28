# FetchContent can repeat the patch step when its update settings change.
execute_process(
  COMMAND "${PATCH_EXECUTABLE}" --dry-run --reverse --force -p1 -i "${PATCH_FILE}"
  RESULT_VARIABLE already_applied
  OUTPUT_QUIET
  ERROR_QUIET
)
if(NOT already_applied EQUAL 0)
  execute_process(
    COMMAND "${PATCH_EXECUTABLE}" --batch --forward -p1 -i "${PATCH_FILE}"
    COMMAND_ERROR_IS_FATAL ANY
  )
endif()
