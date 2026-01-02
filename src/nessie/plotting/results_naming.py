"""Central helpers for result file variant suffixes.

The repo uses variant suffixes embedded in result filenames (and sometimes model labels)
to indicate special run modes.

This module is the single source of truth so that benchmark output naming and plotting
stay consistent.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple


def variant_suffixes(cfg: Dict[str, Any]) -> Tuple[str, ...]:
	"""Return filename suffixes for a config.

	Order matters only for determinism.
	"""
	suffixes = []
	if cfg.get("generate_distraction"):
		suffixes.append("_gendistraction")
	if cfg.get("no_reasoning"):
		suffixes.append("_noreasoning")
	return tuple(suffixes)


def variant_suffix_string(cfg: Dict[str, Any]) -> str:
	return "".join(variant_suffixes(cfg))


def safe_model_slug(model_name: str) -> str:
	return str(model_name).replace("/", "_").replace(":", "_").replace(" ", "_")


def make_results_filename(model_name: str, cfg: Dict[str, Any]) -> str:
	"""Construct a results filename for a given model + config."""
	return f"results_{safe_model_slug(model_name)}{variant_suffix_string(cfg)}.json"


def parse_variants_from_name(name: str) -> Dict[str, bool]:
	"""Infer variant flags from a filename or model label."""
	s = str(name)
	return {
		"generate_distraction": "_gendistraction" in s,
		"no_reasoning": "_noreasoning" in s,
	}

