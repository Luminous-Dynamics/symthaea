#!/usr/bin/env python3
"""Validate internal arithmetic and structure of the LCI-LDS-001 public fixture.

This checks the task pack only. It does not score candidate designs, run a
physical model, establish code compliance, or authorize a study.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PACK_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs" / "research"
    / "LCI_LDS001_LIVING_DESIGN_STUDIO_TASK_PACK_V0_1.json"
)


def area(bbox: list[float]) -> float:
    x0, y0, x1, y1 = bbox
    return (x1 - x0) * (y1 - y0)


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)


def validate_task_pack(pack: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if pack.get("schema") != "lci.lds001.task-pack/v0.1":
        errors.append("unexpected schema identifier")

    site = pack.get("site", {})
    width = float(site.get("width_m", 0))
    height = float(site.get("height_m", 0))
    site_area = width * height
    if not close(site_area, float(site.get("area_m2", -1))):
        errors.append("site area does not equal width × height")

    fixed = site.get("fixed_geometry", {})
    spine = fixed.get("accessible_spine", {})
    spine_box = spine.get("bbox_xyxy", [])
    if len(spine_box) == 4:
        if not close(spine_box[0], 0) or not close(spine_box[2], width):
            errors.append("accessible spine does not span site width")
        if not close(area(spine_box), float(spine.get("area_m2", -1))):
            errors.append("accessible spine area mismatch")
        if not close(spine_box[3] - spine_box[1], float(spine.get("clear_width_m", -1))):
            errors.append("accessible spine clear width mismatch")
    else:
        errors.append("accessible spine bbox must contain four coordinates")

    geometry_area = area(spine_box) if len(spine_box) == 4 else 0.0
    for item in fixed.get("rest_pads", []) + fixed.get("access_spurs", []):
        box = item.get("bbox_xyxy", [])
        if len(box) != 4:
            errors.append(f"{item.get('id', 'unnamed')} bbox must contain four coordinates")
            continue
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            errors.append(f"{item.get('id', 'unnamed')} outside site or invalid bounds")
        if not close(area(box), float(item.get("area_m2", -1))):
            errors.append(f"{item.get('id', 'unnamed')} area mismatch")
        geometry_area += area(box)

    if not close(geometry_area, float(site.get("fixed_hardscape_area_m2", -1))):
        errors.append("fixed hardscape area does not match component geometry")
    residual_pervious = site_area - geometry_area
    if not close(residual_pervious, float(site.get("residual_pervious_area_m2", -1))):
        errors.append("residual pervious area mismatch")

    for pad in fixed.get("rest_pads", []):
        box = pad.get("bbox_xyxy", [])
        if len(box) == 4:
            pad_min_dimension = min(box[2] - box[0], box[3] - box[1])
            if float(pad.get("turning_circle_diameter_m", 0)) > pad_min_dimension:
                errors.append(f"{pad.get('id')} cannot geometrically contain turning circle")

    shade = pack.get("shade", {})
    shade_module = shade.get("module", {})
    shade_area = float(shade_module.get("width_m", 0)) * float(shade_module.get("height_m", 0))
    if not close(shade_area, float(shade_module.get("projected_area_m2", -1))):
        errors.append("shade module projected area mismatch")
    for pad in fixed.get("rest_pads", []):
        required = float(pad.get("required_shade_m2", 0))
        configured = float(pad.get("area_m2", 0)) * float(shade.get("minimum_coverage_fraction_per_rest_pad", 0))
        if required + 1e-6 < configured:
            errors.append(f"{pad.get('id')} shade target below configured coverage fraction")
        if shade_area + 1e-6 < required:
            errors.append(f"{pad.get('id')} cannot meet shade target with one module")

    drainage = pack.get("drainage", {})
    expected = drainage.get("expected", {})
    hardscape = float(site.get("fixed_hardscape_area_m2", 0))
    pervious = float(site.get("residual_pervious_area_m2", 0))
    depth_m = float(pack.get("scenario", {}).get("reference_storm", {}).get("depth_mm", 0)) / 1000
    water = pack.get("water", {})
    roof_area = float(water.get("roof_catchment_area_m2", 0))
    roof_coeff = float(water.get("roof_runoff_coefficient", 0))
    hard_coeff = float(drainage.get("hardscape_runoff_coefficient", 0))
    pervious_coeff = float(drainage.get("pervious_runoff_coefficient", 0))
    hard_runoff = hardscape * depth_m * hard_coeff
    pervious_runoff = pervious * depth_m * pervious_coeff
    site_runoff = hard_runoff + pervious_runoff
    roof_runoff = roof_area * depth_m * roof_coeff
    total_inflow = site_runoff + roof_runoff
    garden_area = float(drainage.get("minimum_rain_garden_area_m2", 0))
    storage_depth = float(drainage.get("temporary_storage_depth_m", 0))
    garden_storage = garden_area * storage_depth
    cistern_m3 = float(water.get("cistern_capacity_l", 0)) / 1000
    cistern_capture = min(roof_runoff, cistern_m3)
    overflow = max(0.0, total_inflow - cistern_capture - garden_storage)
    infiltration = float(pack.get("scenario", {}).get("saturated_infiltration_mm_per_hour", 0)) / 1000
    drawdown_hours = storage_depth / infiltration if infiltration > 0 else math.inf

    computed = {
        "hardscape_runoff_m3": hard_runoff,
        "pervious_runoff_m3": pervious_runoff,
        "site_runoff_m3": site_runoff,
        "roof_runoff_m3": roof_runoff,
        "total_inflow_m3": total_inflow,
        "rain_garden_storage_m3": garden_storage,
        "residual_overflow_m3": overflow,
        "drawdown_hours": drawdown_hours,
    }
    for key, value in computed.items():
        if key not in expected or not close(value, float(expected[key]), tol=1e-4):
            errors.append(f"reference storm arithmetic mismatch: {key}")

    if cistern_m3 + 1e-9 < roof_runoff:
        errors.append("cistern cannot capture assumed roof runoff")
    if overflow > float(drainage.get("receiving_drain_capacity_m3_per_event", 0)) + 1e-9:
        errors.append("residual overflow exceeds receiving drain capacity")
    if drawdown_hours > float(drainage.get("maximum_drawdown_hours", 0)) + 1e-9:
        errors.append("nominal drawdown exceeds configured ceiling")

    planting = pack.get("planting", {})
    module_area = float(planting.get("nominal_module_area_m2", 0))
    minimum_area = float(planting.get("minimum_total_area_m2", 0))
    if module_area <= 0 or minimum_area > residual_pervious + 1e-9:
        errors.append("minimum planting area incompatible with available pervious area")
    if not close(garden_area, float(planting.get("minimum_rain_garden_area_m2", 0))):
        errors.append("drainage and planting rain-garden minima disagree")
    minimum_modules = math.ceil(minimum_area / module_area) if module_area > 0 else math.inf
    min_rg_modules = int(planting.get("minimum_rain_garden_modules", 0))
    if not close(min_rg_modules * module_area, garden_area):
        errors.append("minimum rain-garden modules do not match required area")
    if min_rg_modules > minimum_modules:
        errors.append("rain-garden module minimum exceeds total planting modules")

    modules = planting.get("modules", [])
    codes = {module.get("code") for module in modules}
    if len(codes) != len(modules) or None in codes:
        errors.append("plant module codes must be present and unique")
    if not set(planting.get("habitat_proxy_types", [])).issubset(codes):
        errors.append("habitat proxy references an undefined plant module")
    for module in modules:
        if not close(float(module.get("area_m2", 0)), module_area):
            errors.append(f"module {module.get('code')} area differs from nominal area")
        resource_keys = ("mature_l_week", "establishment_l_week", "maintenance_h_month", "cost_lbc")
        if min(float(module.get(key, -1)) for key in resource_keys) < 0:
            errors.append(f"module {module.get('code')} has negative resource coefficient")

    if float(water.get("mature_budget_l_per_week", 0)) <= 0:
        errors.append("mature irrigation budget must be positive")
    if float(water.get("establishment_budget_l_per_week", 0)) < float(water.get("mature_budget_l_per_week", 0)):
        errors.append("establishment budget is below mature budget")

    budget = pack.get("budget", {})
    if not close(float(budget.get("contingency_fraction", -1)), 0.10):
        errors.append("budget contingency must remain at 10 percent")
    if float(budget.get("cap_lbc", 0)) <= 0:
        errors.append("budget cap must be positive")

    authorizations = pack.get("authorizations", {})
    authorization_keys = ("execution_authorized", "confirmatory_execution_authorized", "claim_authorized")
    if any(authorizations.get(key) is not False for key in authorization_keys):
        errors.append("task pack must not authorize execution, confirmation or claims")
    if not pack.get("variant_policy", {}).get("public_fixture_is_development_only", False):
        errors.append("public fixture must remain development-only")
    if not pack.get("evaluation", {}).get("no_single_creativity_scalar", False):
        errors.append("evaluation must preserve multi-dimensional outcomes")

    return errors


def load_task_pack(path: Path = PACK_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    try:
        pack = load_task_pack()
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: unable to load task pack: {exc}")
        return 2
    errors = validate_task_pack(pack)
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("PASS: LCI-LDS-001 fixture arithmetic and structure are internally consistent.")
    print("NOTE: this is not candidate-design validation, physical simulation or study authorization.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
