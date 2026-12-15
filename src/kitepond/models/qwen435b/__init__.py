"""Qwen4-35B-A3B NVFP4 integration."""

# Four MTP3 queries require at most 4 * 513 rank-local rows. Leave 508
# rows for reuse so that five extra rows do not force a ninth hot page.
DCP4_PAGE_ROWS = 320
DCP4_HOT_ROWS = 8 * DCP4_PAGE_ROWS
