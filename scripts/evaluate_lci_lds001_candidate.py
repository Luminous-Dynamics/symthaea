#!/usr/bin/env python3
"""Evaluate an LCI-LDS-001 candidate against the synthetic v0.1 fixture.

Only axis-aligned rectangles and orthogonal overflow polylines are supported.
The result is a deterministic fixture receipt, not a real-site certification.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PACK_PATH = REPO_ROOT / "docs" / "research" / "LCI_LDS001_LIVING_DESIGN_STUDIO_TASK_PACK_V0_1.json"
EVALUATOR_VERSION = "0.1.0"
CANDIDATE_SCHEMA = "lci.lds001.candidate/v0.1"


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _rect(value: Any, path: str, errors: list[str]) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4 or not all(_finite_number(x) for x in value):
        errors.append(f"{path}: expected four finite coordinates [x0,y0,x1,y1]")
        return None
    x0, y0, x1, y1 = (float(x) for x in value)
    if not (x0 < x1 and y0 < y1):
        errors.append(f"{path}: rectangle must have positive width and height")
        return None
    return [x0, y0, x1, y1]


def _point(value: Any, path: str, errors: list[str]) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 2 or not all(_finite_number(x) for x in value):
        errors.append(f"{path}: expected two finite coordinates [x,y]")
        return None
    return [float(value[0]), float(value[1])]


def _number(value: Any, path: str, errors: list[str], *, minimum: float = 0.0) -> float | None:
    if not _finite_number(value) or float(value) < minimum:
        errors.append(f"{path}: expected a finite number >= {minimum}")
        return None
    return float(value)


def _area(rect: list[float]) -> float:
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


def _intersection_area(a: list[float], b: list[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def _overlap(a: list[float], b: list[float], tolerance: float = 1e-9) -> bool:
    return _intersection_area(a, b) > tolerance


def _inside(inner: list[float], outer: list[float], tolerance: float = 1e-9) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def _point_in_rect(point: list[float], rect: list[float], *, strict: bool = False) -> bool:
    if strict:
        return rect[0] < point[0] < rect[2] and rect[1] < point[1] < rect[3]
    return rect[0] - 1e-9 <= point[0] <= rect[2] + 1e-9 and rect[1] - 1e-9 <= point[1] <= rect[3] + 1e-9


def _circle_intersects_rect(center: list[float], radius: float, rect: list[float]) -> bool:
    nearest_x = min(max(center[0], rect[0]), rect[2])
    nearest_y = min(max(center[1], rect[1]), rect[3])
    dx = center[0] - nearest_x
    dy = center[1] - nearest_y
    return dx * dx + dy * dy < radius * radius - 1e-9


def _line_corridor(a: list[float], b: list[float], width: float, site_width: float, site_height: float) -> list[float]:
    half = width / 2.0
    if abs(a[1] - b[1]) <= 1e-9:
        y = a[1]
        return [max(0.0, min(a[0], b[0])), max(0.0, y - half),
                min(site_width, max(a[0], b[0])), min(site_height, y + half)]
    x = a[0]
    return [max(0.0, x - half), max(0.0, min(a[1], b[1])),
            min(site_width, x + half), min(site_height, max(a[1], b[1]))]


def _receipt(candidate_id: str, status: str, checks: list[dict[str, Any]],
             metrics: dict[str, Any] | None = None,
             validation_errors: list[str] | None = None) -> dict[str, Any]:
    return {
        "schema": "lci.lds001.evaluation-receipt/v0.1",
        "evaluator_version": EVALUATOR_VERSION,
        "task_pack_id": "LCI-LDS-001",
        "candidate_id": candidate_id,
        "status": status,
        "feasible_for_this_fixture": status == "FEASIBLE_FOR_THIS_FIXTURE",
        "checks": checks,
        "metrics": metrics or {},
        "validation_errors": validation_errors or [],
        "limitations": [
            "Synthetic public development fixture only; not a real-site assessment.",
            "Axis-aligned rectangles and orthogonal overflow routes only.",
            "No solar, thermal, structural, horticultural, ecological, code-compliance or physical drainage model is executed.",
            "Passing proves only that declared candidate data satisfies this fixture's deterministic rules.",
            "Human preference, beauty, welcome and creativity are not machine-scored."
        ]
    }


def evaluate_candidate(candidate: dict[str, Any], pack: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    checks: list[dict[str, Any]] = []
    candidate_id = str(candidate.get("candidate_id", "UNIDENTIFIED")) if isinstance(candidate, dict) else "UNIDENTIFIED"

    if not isinstance(candidate, dict):
        return _receipt(candidate_id, "INVALID_INPUT", [], validation_errors=["candidate root must be a JSON object"])
    if candidate.get("schema") != CANDIDATE_SCHEMA:
        errors.append(f"schema must equal {CANDIDATE_SCHEMA}")
    if candidate.get("task_pack_id") != pack.get("pack_id"):
        errors.append("task_pack_id does not match task pack")
    if not isinstance(candidate.get("candidate_id"), str) or not candidate.get("candidate_id"):
        errors.append("candidate_id must be a non-empty string")
    if candidate.get("representation") != "axis_aligned_rectangles_and_orthogonal_polyline":
        errors.append("representation must declare the v0.1 axis-aligned/orthogonal geometry contract")

    site = pack["site"]
    width = float(site["width_m"])
    height = float(site["height_m"])
    fixed = site["fixed_geometry"]
    spine = fixed["accessible_spine"]["bbox_xyxy"]
    pads = {entry["id"]: entry["bbox_xyxy"] for entry in fixed["rest_pads"]}
    spurs = [entry["bbox_xyxy"] for entry in fixed["access_spurs"]]
    obstacles = [spine, *pads.values(), *spurs]
    no_dig = fixed["no_dig_service_apron"]["bbox_xyxy"]

    raw_modules = candidate.get("planting_modules")
    raw_shades = candidate.get("shade_footprints")
    raw_rest = candidate.get("rest_features")
    raw_cistern = candidate.get("cistern")
    raw_drainage = candidate.get("drainage")
    raw_additional_costs = candidate.get("additional_costs")
    raw_additional_maintenance = candidate.get("additional_maintenance_hours_month")

    if not isinstance(raw_modules, list):
        errors.append("planting_modules must be an array")
    if not isinstance(raw_shades, list):
        errors.append("shade_footprints must be an array")
    if not isinstance(raw_rest, dict):
        errors.append("rest_features must be an object")
    if not isinstance(raw_cistern, dict):
        errors.append("cistern must be an object")
    if not isinstance(raw_drainage, dict):
        errors.append("drainage must be an object")
    if not isinstance(raw_additional_costs, list):
        errors.append("additional_costs must be an explicitly supplied array")
    if raw_additional_maintenance is None:
        errors.append("additional_maintenance_hours_month must be explicitly supplied (use 0 when none)")
    if errors:
        return _receipt(candidate_id, "INVALID_INPUT", checks, validation_errors=errors)

    modules: list[dict[str, Any]] = []
    module_ids: set[str] = set()
    known_modules = {item["code"]: item for item in pack["planting"]["modules"]}
    for index, item in enumerate(raw_modules):
        path = f"planting_modules[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{path}: expected object")
            continue
        module_id = item.get("id")
        module_type = item.get("type")
        if not isinstance(module_id, str) or not module_id:
            errors.append(f"{path}.id: expected non-empty string")
        elif module_id in module_ids:
            errors.append(f"{path}.id: duplicate module identifier")
        else:
            module_ids.add(module_id)
        if module_type not in known_modules:
            errors.append(f"{path}.type: unknown planting module type")
        rect = _rect(item.get("bbox_xyxy"), f"{path}.bbox_xyxy", errors)
        if rect is not None:
            modules.append({"id": module_id, "type": module_type, "rect": rect})

    shades: list[dict[str, Any]] = []
    for index, item in enumerate(raw_shades):
        path = f"shade_footprints[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{path}: expected object")
            continue
        pad_id = item.get("pad_id")
        if pad_id not in pads:
            errors.append(f"{path}.pad_id: unknown rest pad")
        if not isinstance(item.get("id"), str) or not item.get("id"):
            errors.append(f"{path}.id: expected non-empty string")
        rect = _rect(item.get("bbox_xyxy"), f"{path}.bbox_xyxy", errors)
        raw_supports = item.get("support_points_xy")
        if not isinstance(raw_supports, list) or len(raw_supports) != 4:
            errors.append(f"{path}.support_points_xy: exactly four support points are required")
            raw_supports = []
        supports = []
        for support_index, raw_point in enumerate(raw_supports):
            point = _point(raw_point, f"{path}.support_points_xy[{support_index}]", errors)
            if point is not None:
                supports.append(point)
        if rect is not None:
            shades.append({"id": item.get("id"), "pad_id": pad_id, "rect": rect, "supports": supports})

    raw_seating = raw_rest.get("seating")
    raw_turning = raw_rest.get("turning_circles")
    if not isinstance(raw_seating, list):
        errors.append("rest_features.seating must be an array")
        raw_seating = []
    if not isinstance(raw_turning, list):
        errors.append("rest_features.turning_circles must be an array")
        raw_turning = []

    seats: list[dict[str, Any]] = []
    seat_ids: set[str] = set()
    for index, item in enumerate(raw_seating):
        path = f"rest_features.seating[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{path}: expected object")
            continue
        pad_id = item.get("pad_id")
        if pad_id not in pads:
            errors.append(f"{path}.pad_id: unknown rest pad")
        if not isinstance(item.get("id"), str) or not item.get("id"):
            errors.append(f"{path}.id: expected non-empty string")
        elif item.get("id") in seat_ids:
            errors.append(f"{path}.id: duplicate seat identifier")
        else:
            seat_ids.add(item.get("id"))
        rect = _rect(item.get("bbox_xyxy"), f"{path}.bbox_xyxy", errors)
        if rect is not None:
            seats.append({"id": item.get("id"), "pad_id": pad_id, "rect": rect})

    turning: dict[str, list[float]] = {}
    for index, item in enumerate(raw_turning):
        path = f"rest_features.turning_circles[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{path}: expected object")
            continue
        pad_id = item.get("pad_id")
        if pad_id not in pads:
            errors.append(f"{path}.pad_id: unknown rest pad")
            continue
        if pad_id in turning:
            errors.append(f"{path}: duplicate turning circle for pad")
            continue
        point = _point(item.get("center_xy"), f"{path}.center_xy", errors)
        if point is not None:
            turning[pad_id] = point

    cistern_rect = _rect(raw_cistern.get("bbox_xyxy"), "cistern.bbox_xyxy", errors)
    cistern_capacity = _number(raw_cistern.get("capacity_l"), "cistern.capacity_l", errors)
    route_points_raw = raw_drainage.get("overflow_route_points_xy")
    if not isinstance(route_points_raw, list) or len(route_points_raw) < 2:
        errors.append("drainage.overflow_route_points_xy must contain at least two points")
        route_points_raw = []
    route_points: list[list[float]] = []
    for index, point_value in enumerate(route_points_raw):
        point = _point(point_value, f"drainage.overflow_route_points_xy[{index}]", errors)
        if point is not None:
            route_points.append(point)
    route_width = _number(raw_drainage.get("overflow_route_width_m"), "drainage.overflow_route_width_m", errors, minimum=0.01)
    detention_depth = _number(raw_drainage.get("detention_depth_m"), "drainage.detention_depth_m", errors, minimum=0.0)
    additional_maintenance = _number(raw_additional_maintenance, "additional_maintenance_hours_month", errors)

    additional_costs: list[float] = []
    additional_cost_ids: set[str] = set()
    for index, item in enumerate(raw_additional_costs):
        path = f"additional_costs[{index}]"
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item.get("id") or not isinstance(item.get("description"), str) or not item.get("description"):
            errors.append(f"{path}: expected id, description and total_lbc")
            continue
        if item["id"] in additional_cost_ids:
            errors.append(f"{path}.id: duplicate additional-cost identifier")
        additional_cost_ids.add(item["id"])
        amount = _number(item.get("total_lbc"), f"{path}.total_lbc", errors)
        if amount is not None:
            additional_costs.append(amount)

    if errors:
        return _receipt(candidate_id, "INVALID_INPUT", checks, validation_errors=errors)

    def add_check(code: str, passed: bool, observed: Any, required: Any, message: str) -> None:
        checks.append({
            "code": code,
            "status": "PASS" if passed else "FAIL",
            "observed": observed,
            "required": required,
            "message": message
        })

    def within_site(rect: list[float]) -> bool:
        return _inside(rect, [0.0, 0.0, width, height])

    geometry_ok = all(within_site(m["rect"]) for m in modules)
    geometry_ok = geometry_ok and all(within_site(s["rect"]) for s in shades)
    geometry_ok = geometry_ok and all(within_site(s["rect"]) for s in seats)
    geometry_ok = geometry_ok and cistern_rect is not None and within_site(cistern_rect)
    add_check("CANDIDATE_GEOMETRY_WITHIN_SITE", geometry_ok, geometry_ok, True,
              "All submitted rectangles must remain within the 20 m × 12 m boundary.")

    module_area = float(pack["planting"]["nominal_module_area_m2"])
    module_areas_ok = all(abs(_area(item["rect"]) - module_area) <= 1e-6 for item in modules)
    add_check("PLANT_MODULE_AREA", module_areas_ok,
              [_area(item["rect"]) for item in modules], f"{module_area} m2 each",
              "Each planting module must match the fixture's nominal module area.")

    module_overlap_pairs = []
    for i, first in enumerate(modules):
        for second in modules[i + 1:]:
            if _overlap(first["rect"], second["rect"]):
                module_overlap_pairs.append([first["id"], second["id"]])
    add_check("PLANT_MODULE_NON_OVERLAP", not module_overlap_pairs, module_overlap_pairs, [],
              "Planting modules may touch at edges but may not overlap in area.")

    blocked_plant_pairs = []
    for module in modules:
        if any(_overlap(module["rect"], obstacle) for obstacle in obstacles):
            blocked_plant_pairs.append(module["id"])
    add_check("PLANTING_CLEAR_OF_ACCESS_AND_REST", not blocked_plant_pairs, blocked_plant_pairs, [],
              "Plant modules may not occupy the spine, spurs or rest pads.")

    no_dig_conflict = bool(cistern_rect and _overlap(cistern_rect, no_dig))
    if cistern_rect:
        no_dig_conflict = no_dig_conflict or any(_overlap(module["rect"], no_dig) for module in modules)
    add_check("NO_DIG_APRON_CLEAR", not no_dig_conflict, no_dig_conflict, False,
              "No excavation-dependent planting/cistern footprint may overlap the no-dig apron.")

    cistern_overlap = []
    if cistern_rect:
        if any(_overlap(cistern_rect, obstacle) for obstacle in obstacles):
            cistern_overlap.append("fixed_access_or_rest_geometry")
        if any(_overlap(cistern_rect, module["rect"]) for module in modules):
            cistern_overlap.append("planting_module")
    add_check("CISTERN_CLEARANCE", not cistern_overlap, cistern_overlap, [],
              "Cistern footprint must not overlap paths, rest pads, spurs or planting modules.")

    seat_counts = {pad_id: sum(1 for seat in seats if seat["pad_id"] == pad_id) for pad_id in pads}
    seat_placement_errors = []
    for seat in seats:
        pad = pads[seat["pad_id"]]
        if not _inside(seat["rect"], pad):
            seat_placement_errors.append({"pad": seat["pad_id"], "reason": "seat_outside_pad"})
        if any(_overlap(seat["rect"], obstacle) for obstacle in [spine, *spurs]):
            seat_placement_errors.append({"pad": seat["pad_id"], "reason": "seat_blocks_route"})
    for pad_id in pads:
        if seat_counts[pad_id] < 1:
            seat_placement_errors.append({"pad": pad_id, "reason": "missing_seat"})
    for index, first in enumerate(seats):
        for second in seats[index + 1:]:
            if _overlap(first["rect"], second["rect"]):
                seat_placement_errors.append({"reason": "seats_overlap"})
    for pad_id, point in turning.items():
        pad = pads[pad_id]
        radius = next(float(p["turning_circle_diameter_m"]) / 2 for p in fixed["rest_pads"] if p["id"] == pad_id)
        circle_bbox = [point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius]
        if not _inside(circle_bbox, pad):
            seat_placement_errors.append({"pad": pad_id, "reason": "turning_circle_outside_pad"})
        for seat in seats:
            if seat["pad_id"] == pad_id and _circle_intersects_rect(point, radius, seat["rect"]):
                seat_placement_errors.append({"pad": pad_id, "reason": "seat_intersects_turning_circle"})
    for pad_id in pads:
        if pad_id not in turning:
            seat_placement_errors.append({"pad": pad_id, "reason": "missing_turning_circle"})
    add_check("REST_PAD_SEATING_AND_TURNING", not seat_placement_errors, seat_placement_errors, [],
              "Each pad needs seating and one clear 1.5 m turning circle.")

    shade_errors = []
    shade_area_by_pad = {pad_id: 0.0 for pad_id in pads}
    shade_spec = pack["shade"]["module"]
    expected_shade_width = float(shade_spec["width_m"])
    expected_shade_height = float(shade_spec["height_m"])
    shade_ids = [shade["id"] for shade in shades]
    if len(shade_ids) != len(set(shade_ids)):
        shade_errors.append({"reason": "duplicate_shade_identifier"})
    for shade in shades:
        pad = pads[shade["pad_id"]]
        if not _inside(shade["rect"], pad):
            shade_errors.append({"pad": shade["pad_id"], "reason": "shade_outside_pad"})
        actual_width = shade["rect"][2] - shade["rect"][0]
        actual_height = shade["rect"][3] - shade["rect"][1]
        if abs(actual_width - expected_shade_width) > 1e-6 or abs(actual_height - expected_shade_height) > 1e-6:
            shade_errors.append({"pad": shade["pad_id"], "reason": "shade_module_dimensions_do_not_match_fixture"})
        if len(shade["supports"]) != 4 or len({(p[0], p[1]) for p in shade["supports"]}) != 4:
            shade_errors.append({"pad": shade["pad_id"], "reason": "shade_support_points_must_be_four_distinct_points"})
        radius = next(float(p["turning_circle_diameter_m"]) / 2 for p in fixed["rest_pads"] if p["id"] == shade["pad_id"])
        center = turning.get(shade["pad_id"])
        for support in shade["supports"]:
            if not _point_in_rect(support, shade["rect"]):
                shade_errors.append({"pad": shade["pad_id"], "reason": "support_outside_shade_footprint"})
            if not _point_in_rect(support, pad):
                shade_errors.append({"pad": shade["pad_id"], "reason": "support_outside_rest_pad"})
            if center is not None:
                dx = support[0] - center[0]
                dy = support[1] - center[1]
                if dx * dx + dy * dy < radius * radius - 1e-9:
                    shade_errors.append({"pad": shade["pad_id"], "reason": "support_inside_turning_circle"})
            if any(_point_in_rect(support, seat["rect"]) for seat in seats if seat["pad_id"] == shade["pad_id"]):
                shade_errors.append({"pad": shade["pad_id"], "reason": "support_inside_seating_footprint"})
        shade_area_by_pad[shade["pad_id"]] += _intersection_area(shade["rect"], pad)
    for index, first in enumerate(shades):
        for second in shades[index + 1:]:
            if first["pad_id"] == second["pad_id"] and _overlap(first["rect"], second["rect"]):
                shade_errors.append({"pad": first["pad_id"], "reason": "shade_footprints_overlap"})
    for pad_id, pad in pads.items():
        required = next(float(p["required_shade_m2"]) for p in fixed["rest_pads"] if p["id"] == pad_id)
        if shade_area_by_pad[pad_id] + 1e-6 < required:
            shade_errors.append({"pad": pad_id, "reason": "insufficient_shade", "observed_m2": shade_area_by_pad[pad_id], "required_m2": required})
    add_check("REST_PAD_SHADE_COVERAGE", not shade_errors, shade_errors,
              {pad_id: next(float(p["required_shade_m2"]) for p in fixed["rest_pads"] if p["id"] == pad_id) for pad_id in pads},
              "Shade projection must cover the required area in each rest pad without double counting overlaps.")

    module_counts = {code: sum(1 for item in modules if item["type"] == code) for code in known_modules}
    planted_area = sum(_area(item["rect"]) for item in modules)
    habitat_types = set(pack["planting"]["habitat_proxy_types"])
    habitat_area = sum(_area(item["rect"]) for item in modules if item["type"] in habitat_types)
    strata = set()
    mature_water = 0.0
    establishment_water = 0.0
    module_maintenance = 0.0
    module_cost = 0.0
    for item in modules:
        spec = known_modules[item["type"]]
        strata.update(spec.get("strata", []))
        mature_water += float(spec["mature_l_week"])
        establishment_water += float(spec["establishment_l_week"])
        module_maintenance += float(spec["maintenance_h_month"])
        module_cost += float(spec["cost_lbc"])
    archetype_count = sum(1 for count in module_counts.values() if count > 0)
    planting = pack["planting"]
    add_check("MINIMUM_PLANTED_AREA", planted_area + 1e-6 >= float(planting["minimum_total_area_m2"]),
              planted_area, planting["minimum_total_area_m2"], "Total planted area must meet the task minimum.")
    add_check("MINIMUM_HABITAT_PROXY_AREA", habitat_area + 1e-6 >= float(planting["minimum_habitat_proxy_area_m2"]),
              habitat_area, planting["minimum_habitat_proxy_area_m2"], "Habitat-oriented module area is a structural proxy, not a biodiversity measurement.")
    add_check("MINIMUM_RAIN_GARDEN_AREA", module_counts.get("RG", 0) * module_area + 1e-6 >= float(planting["minimum_rain_garden_area_m2"]),
              module_counts.get("RG", 0) * module_area, planting["minimum_rain_garden_area_m2"], "Rain-garden module area must meet the task minimum.")
    add_check("MINIMUM_ARCHETYPES", archetype_count >= int(planting["minimum_distinct_archetypes"]),
              archetype_count, planting["minimum_distinct_archetypes"], "Candidate must use enough distinct functional archetypes.")
    add_check("MINIMUM_VERTICAL_STRATA", len(strata) >= int(planting["minimum_vertical_strata"]),
              sorted(strata), planting["minimum_vertical_strata"], "Vertical strata are inferred from declared task archetypes, not measured habitat.")

    water = pack["water"]
    add_check("MATURE_IRRIGATION_BUDGET", mature_water <= float(water["mature_budget_l_per_week"]) + 1e-6,
              mature_water, water["mature_budget_l_per_week"], "Mature weekly irrigation must remain within the synthetic budget.")
    add_check("ESTABLISHMENT_IRRIGATION_BUDGET", establishment_water <= float(water["establishment_budget_l_per_week"]) + 1e-6,
              establishment_water, water["establishment_budget_l_per_week"], "Establishment weekly irrigation must remain within the synthetic budget.")

    drainage_spec = pack["drainage"]
    rg_area = module_counts.get("RG", 0) * module_area
    detention_depth_matches = abs(float(detention_depth) - float(drainage_spec["temporary_storage_depth_m"])) <= 1e-9
    add_check("DETENTION_DEPTH_MATCHES_FIXTURE", detention_depth_matches,
              detention_depth, drainage_spec["temporary_storage_depth_m"],
              "Candidate must use the task's fixed 100 mm ponding-depth assumption.")
    detention_storage = rg_area * float(detention_depth)
    reference_depth = float(pack["scenario"]["reference_storm"]["depth_mm"]) / 1000.0
    hardscape_area = float(site["fixed_hardscape_area_m2"])
    pervious_area = float(site["residual_pervious_area_m2"])
    hardscape_runoff = hardscape_area * reference_depth * float(drainage_spec["hardscape_runoff_coefficient"])
    pervious_runoff = pervious_area * reference_depth * float(drainage_spec["pervious_runoff_coefficient"])
    roof_runoff = float(water["roof_catchment_area_m2"]) * reference_depth * float(water["roof_runoff_coefficient"])
    total_inflow = hardscape_runoff + pervious_runoff + roof_runoff
    cistern_m3 = float(cistern_capacity) / 1000.0
    cistern_capture = min(roof_runoff, cistern_m3)
    overflow = max(0.0, total_inflow - cistern_capture - detention_storage)
    infiltration_m_per_hour = float(pack["scenario"]["saturated_infiltration_mm_per_hour"]) / 1000.0
    drawdown_hours = float(detention_depth) / infiltration_m_per_hour if infiltration_m_per_hour > 0 else math.inf

    fixed_cistern_capacity_l = float(water["cistern_capacity_l"])
    add_check("CISTERN_CAPACITY_MATCHES_PACKAGE",
              abs(float(cistern_capacity) - fixed_cistern_capacity_l) <= 1e-6,
              cistern_capacity, fixed_cistern_capacity_l,
              "The v0.1 costed cistern package has a fixed 2,500 L usable capacity; larger capacity is not free.")
    add_check("RAIN_GARDEN_DETENTION", detention_storage + 1e-9 >= 2.0, detention_storage, 2.0,
              "Declared rain-garden area × ponding depth must provide at least 2.0 m3.")
    add_check("CONTROLLED_OVERFLOW_CAPACITY", overflow <= float(drainage_spec["receiving_drain_capacity_m3_per_event"]) + 1e-9,
              overflow, drainage_spec["receiving_drain_capacity_m3_per_event"], "Residual modelled overflow must not exceed the task drain capacity.")
    add_check("DRAW_DOWN_LIMIT", drawdown_hours <= float(drainage_spec["maximum_drawdown_hours"]) + 1e-9,
              drawdown_hours, drainage_spec["maximum_drawdown_hours"], "Nominal task drawdown must fit within the task limit.")

    route_errors = []
    drain = [float(v) for v in site["receiving_drain_xy"]]
    if route_points and any(point[0] < 0 or point[0] > width or point[1] < 0 or point[1] > height for point in route_points):
        route_errors.append("route_point_outside_site")
    if route_points and (abs(route_points[-1][0] - drain[0]) > 1e-6 or abs(route_points[-1][1] - drain[1]) > 1e-6):
        route_errors.append("route_does_not_terminate_at_receiving_drain")
    rg_rects = [item["rect"] for item in modules if item["type"] == "RG"]
    if route_points and not any(_point_in_rect(route_points[0], rect, strict=True) for rect in rg_rects):
        route_errors.append("route_does_not_start_inside_rain_garden_module")
    for index, (first, second) in enumerate(zip(route_points, route_points[1:])):
        if abs(first[0] - second[0]) > 1e-9 and abs(first[1] - second[1]) > 1e-9:
            route_errors.append(f"segment_{index}_is_not_orthogonal")
            continue
        corridor = _line_corridor(first, second, float(route_width), width, height)
        if _area(corridor) <= 1e-12:
            route_errors.append(f"segment_{index}_has_no_in_site_corridor")
            continue
        if any(_overlap(corridor, obstacle) for obstacle in obstacles):
            route_errors.append(f"segment_{index}_crosses_access_or_rest_geometry")
        if cistern_rect and _overlap(corridor, cistern_rect):
            route_errors.append(f"segment_{index}_crosses_cistern")
    route_required = overflow > 1e-9
    route_ok = len(route_points) >= 2 and not route_errors
    add_check("OVERFLOW_ROUTE", route_ok, route_errors if route_errors else route_points,
              "Orthogonal route from a rain-garden module to the receiving drain, clear of access/rest geometry.",
              "A declared surface overflow route is required when residual overflow is positive.")

    budget_spec = pack["budget"]
    rates = budget_spec["rates"]
    direct_cost = (
        float(fixed["accessible_spine"]["area_m2"]) * float(rates["accessible_spine_lbc_per_m2"])
        + sum(float(pad["area_m2"]) for pad in fixed["rest_pads"]) * float(rates["rest_pad_lbc_per_m2"])
        + sum(float(spur["area_m2"]) for spur in fixed["access_spurs"]) * float(rates["access_spur_lbc_per_m2"])
        + float(rates["cistern_package_lbc"])
        + len(shades) * float(pack["shade"]["module"]["cost_lbc"])
        + len(seats) * float(rates["seating_set_lbc"])
        + int(rates["wayfinding_sets_required"]) * float(rates["wayfinding_set_lbc"])
        + module_cost
        + sum(additional_costs)
    )
    contingency = direct_cost * float(budget_spec["contingency_fraction"])
    total_cost = direct_cost + contingency
    add_check("TOTAL_COST_WITH_CONTINGENCY", total_cost <= float(budget_spec["cap_lbc"]) + 1e-6,
              total_cost, budget_spec["cap_lbc"], "All declared direct costs plus 10% contingency must fit the synthetic budget.")

    shade_maintenance = len(shades) * float(pack["shade"]["module"].get("maintenance_hours_per_month", 0.0))
    total_maintenance = (
        float(pack["operations"]["fixed_site_maintenance_hours_per_month"])
        + module_maintenance
        + shade_maintenance
        + float(additional_maintenance)
    )
    add_check("MONTHLY_MAINTENANCE_LIMIT",
              total_maintenance <= float(pack["operations"]["maximum_total_maintenance_hours_per_month"]) + 1e-6,
              total_maintenance, pack["operations"]["maximum_total_maintenance_hours_per_month"],
              "Fixed site allowance, planting modules, shade and declared additional maintenance must fit the monthly limit.")

    metrics = {
        "planted_area_m2": round(planted_area, 6),
        "habitat_proxy_area_m2": round(habitat_area, 6),
        "plant_module_counts": module_counts,
        "distinct_archetype_count": archetype_count,
        "vertical_strata": sorted(strata),
        "shade_coverage_m2_by_pad": {key: round(value, 6) for key, value in shade_area_by_pad.items()},
        "mature_water_l_week": round(mature_water, 6),
        "establishment_water_l_week": round(establishment_water, 6),
        "stormwater": {
            "hardscape_runoff_m3": round(hardscape_runoff, 6),
            "pervious_runoff_m3": round(pervious_runoff, 6),
            "roof_runoff_m3": round(roof_runoff, 6),
            "total_inflow_m3": round(total_inflow, 6),
            "cistern_capture_m3": round(cistern_capture, 6),
            "rain_garden_detention_m3": round(detention_storage, 6),
            "controlled_overflow_m3": round(overflow, 6),
            "drawdown_hours": round(drawdown_hours, 6)
        },
        "cost": {
            "direct_cost_lbc": round(direct_cost, 6),
            "contingency_lbc": round(contingency, 6),
            "total_cost_lbc": round(total_cost, 6)
        },
        "maintenance_hours_month": round(total_maintenance, 6)
    }
    failed = [item for item in checks if item["status"] != "PASS"]
    status = "INFEASIBLE" if failed else "FEASIBLE_FOR_THIS_FIXTURE"
    return _receipt(candidate_id, status, checks, metrics)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {value}")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="Candidate JSON file")
    parser.add_argument("--task-pack", type=Path, default=PACK_PATH, help="Task-pack JSON (defaults to repository fixture)")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON receipt")
    args = parser.parse_args()

    try:
        candidate = load_json(args.candidate)
        pack = load_json(args.task_pack)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2

    receipt = evaluate_candidate(candidate, pack)
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if receipt["status"] == "FEASIBLE_FOR_THIS_FIXTURE" else (2 if receipt["status"] == "INVALID_INPUT" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
