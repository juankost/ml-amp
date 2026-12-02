#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Per-task success criteria for RoboCasa365, appended to the instruction when enabled.

Each note paraphrases the task's own `_check_success()` (cited per entry) so the agent knows what
the benchmark scores, including conditions with no visible feedback. Off by default: set
AMP_ROBOCASA_SUCCESS_NOTES=1. The episode record carries the note, so runs with and without it
stay distinguishable."""

from __future__ import annotations

import os

ENV = "AMP_ROBOCASA_SUCCESS_NOTES"

NOTES: dict[str, str] = {
    # robocasa/environments/kitchen/atomic/kitchen_microwave.py MicrowavePressButton._check_success
    # and robocasa/models/fixtures/microwave.py update_state / gripper_button_far (th=0.15)
    "TurnOnMicrowave": (
        "The microwave switches on the moment any part of the gripper touches its START button, "
        "unless its door is open 90% or more (a wide-open door forces it off). Nothing visible changes when that happens (no light, no display "
        "change). The task counts as complete only when the microwave is on AND the gripper's "
        "end-effector is more than 15 cm from the START button. Success is checked after every "
        "motion step."
    ),
    "TurnOffMicrowave": (
        "The microwave switches off the moment any part of the gripper touches its STOP button "
        "(or when its door is opened 90% or more). Nothing visible changes when that happens. The task counts "
        "as complete only when the microwave is off AND the gripper's end-effector is more than "
        "15 cm from the STOP button. Success is checked after every motion step."
    ),
    # ---- atomic_seen ----
    # robocasa/environments/kitchen/atomic/kitchen_blender.py CloseBlenderLid._check_success;
    # robocasa/models/fixtures/blender.py Blender.update_state (_BLENDER_LID_POS_THRESH=0.04,
    # check_fxtr_upright th=7 deg on roll and pitch); object_utils.gripper_fxtr_far(lid body, th=0.15)
    "CloseBlenderLid": (
        "The lid counts as on the blender only when its center is within 4 cm of its seated "
        "position on top of the blender AND it is tilted less than 7 degrees from upright. The task "
        "counts as complete only when the lid is seated that way AND the gripper's end-effector is "
        "more than 15 cm from the lid's center, so the lid must be released and the gripper moved "
        "away. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_doors.py CloseFridge -> ManipulateDoor._check_success
    # (behavior close); robocasa/models/fixtures/fridge.py Fridge.is_closed(compartment="fridge",
    # reg_type="door", th=0.005) -> fixture.py Fixture.is_closed (every fridge door joint, normalized)
    "CloseFridge": (
        "The task counts as complete only when every door of the main fridge compartment (both doors "
        "on a two-door fridge) is closed to within 0.5% of its hinge range, i.e. essentially fully "
        "shut. A door left slightly ajar does not count. Freezer doors are not checked, and there is "
        "no requirement on where the gripper ends up. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_doors.py CloseToasterOvenDoor._check_success;
    # toaster_oven.py has no override -> fixture.py Fixture.is_closed(th=0.005) on its door joints
    "CloseToasterOvenDoor": (
        "The task counts as complete only when the toaster oven door is closed to within 0.5% of its "
        "hinge range, i.e. essentially fully shut. A door left slightly ajar does not count. There "
        "is no requirement on where the gripper ends up. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_coffee.py CoffeeSetupMug -> PickPlaceCoffee._check_success
    # (counter_to_machine); coffee_machine.py check_receptacle_placement_for_pouring (xy_thresh=0.04,
    # |dz|<0.10 to receptacle_place_site); object_utils.gripper_obj_far(th=0.25 default)
    "CoffeeSetupMug": (
        "The mug counts as under the dispenser only when its center is within 4 cm horizontally of "
        "the cup spot under the dispenser AND within 10 cm of it vertically. The task counts as "
        "complete only when the mug is placed that way AND the gripper's end-effector is more than "
        "25 cm from the mug's center, so the mug must be released and the gripper moved away. "
        "Whether the mug is upright is not checked. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_navigate.py NavigateKitchen._check_success
    # (base xy within 0.20 m of target_pos, cos(yaw error) >= 0.98, i.e. ~11.5 deg); target pose from
    # utils/env_utils.py compute_robot_base_placement_pose(target fixture), no offset
    "NavigateKitchen": (
        "Success is measured against a hidden reference pose for the robot's mobile base: directly "
        "in front of the target, lined up with its center and facing it squarely, at the usual "
        "working distance from the counter or appliance front. The task counts as complete only when "
        "the base center is within 20 cm horizontally of that pose AND the base heading is within "
        "about 11 degrees of it. The arm and gripper are not checked. Success is checked after every "
        "motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_doors.py OpenCabinet -> ManipulateDoor._check_success
    # (behavior open); fixture.py Fixture.is_open(th=0.90) on every door joint; cabinets.py hinge range
    # 0..1.57 rad (cabinet_single.xml, cabinet_hinge.xml)
    "OpenCabinet": (
        "The task counts as complete only when every door of the cabinet (both doors on a two-door "
        "cabinet) is open to at least 90% of its hinge range, about 81 of the maximum 90 degrees. A "
        "partly opened door does not count. There is no requirement on where the gripper ends up. "
        "Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_drawer.py OpenDrawer -> ManipulateDrawer._check_success
    # (door state >= 0.95); cabinets.py Drawer.get_door_state normalizes slide travel by
    # size[1]*0.55 (0.55 x the drawer's full depth)
    "OpenDrawer": (
        "Only the drawer named in the instruction is checked. The task counts as complete only when "
        "it is pulled out by at least about 52% of its front-to-back depth (95% of a reference "
        "travel equal to 55% of the depth). A smaller opening does not count, even if the drawer "
        "looks open. There is no requirement on where the gripper ends up. Success is checked after "
        "every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_stand_mixer.py OpenStandMixerHead._check_success
    # (head > 0.99); stand_mixer.py StandMixer.update_state/get_state (_head_value = normalized head joint)
    "OpenStandMixerHead": (
        "The task counts as complete only when the stand mixer head is tilted up to more than 99% of "
        "its hinge range, i.e. all the way to its upper stop. A head that is raised but short of the "
        "stop does not count. There is no requirement on where the gripper ends up. Success is "
        "checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_pick_place.py PickPlaceCounterToCabinet._check_success;
    # object_utils.obj_inside_of (all 8 bbox corners inside an interior region, th=0.05);
    # object_utils.gripper_obj_far(th=0.25)
    "PickPlaceCounterToCabinet": (
        "The object counts as in the cabinet only when its whole bounding box (all eight corners) "
        "lies inside the cabinet's interior space, with at most 5 cm tolerance. The task counts as "
        "complete only when the object is inside that way AND the gripper's end-effector is more "
        "than 25 cm from the object's center, so the object must be released and the gripper moved "
        "away. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_pick_place.py PickPlaceCounterToStove._check_success;
    # object_utils.check_obj_in_receptacle(obj, pan, th=0.07: contact AND xy dist < 0.07 m);
    # object_utils.gripper_obj_far(th=0.25)
    "PickPlaceCounterToStove": (
        "The object counts as in the pan only when it is touching the pan AND its center is within "
        "7 cm horizontally of the pan's center. The task counts as complete only when that holds AND "
        "the gripper's end-effector is more than 25 cm from the object's center, so the object must "
        "be released and the gripper moved away. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_pick_place.py PickPlaceDrawerToCounter._check_success;
    # object_utils.check_obj_any_counter_contact (contact with any Counter fixture);
    # object_utils.gripper_obj_far(th=0.25)
    "PickPlaceDrawerToCounter": (
        "The task counts as complete only when the object is touching a countertop (any counter in "
        "the kitchen) AND the gripper's end-effector is more than 25 cm from the object's center, so "
        "the object must be released and the gripper moved away. Resting only on another object, a "
        "cabinet or the drawer does not count. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_pick_place.py PickPlaceSinkToCounter._check_success;
    # object_utils.check_obj_in_receptacle(obj, container; th = 0.7 x container horizontal_radius);
    # check_contact(container, counter); object_utils.gripper_obj_far(th=0.25)
    "PickPlaceSinkToCounter": (
        "The object counts as on the container only when it is touching the container AND its "
        "center is horizontally within 70% of the container's radius from the container's center. "
        "The task counts as complete only when that holds AND the container is touching the counter "
        "AND the gripper's end-effector is more than 25 cm from the object's center, so the object "
        "must be released and the gripper moved away. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_pick_place.py PickPlaceToasterToCounter._check_success;
    # object_utils.check_obj_in_receptacle(obj, plate; th = 0.7 x plate horizontal_radius);
    # object_utils.gripper_obj_far(th=0.25)
    "PickPlaceToasterToCounter": (
        "The toasted item counts as on the plate only when it is touching the plate AND its center "
        "is horizontally within 70% of the plate's radius from the plate's center. The task counts "
        "as complete only when that holds AND the gripper's end-effector is more than 25 cm from the "
        "item's center, so the item must be released and the gripper moved away. Success is checked "
        "after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_drawer.py SlideDishwasherRack._check_success
    # (should_pull sampled per episode: rack >= 0.95 if out, <= 0.05 if in);
    # dishwasher.py Dishwasher.update_state/get_state (rack1_joint, normalized)
    "SlideDishwasherRack": (
        "Only the top rack is checked. If the instruction says out, the task counts as complete only "
        "when the rack is pulled to at least 95% of its travel. If it says in, it counts only when "
        "the rack is pushed to within 5% of fully in. A partial slide does not count. There is no "
        "requirement on where the gripper ends up. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_stove.py TurnOffStove -> ManipulateStoveKnob._check_success
    # (not burner_on for the sampled knob); stove.py Stove.is_burner_on (on iff 0.35 <= angle mod 2pi
    # <= 2pi - 0.35)
    "TurnOffStove": (
        "Only the knob of the burner named in the instruction is checked. That burner counts as off "
        "when its knob is within 0.35 rad (about 20 degrees) of the off position, measured either "
        "way around. The task counts as complete as soon as that holds. There is no requirement on "
        "where the gripper ends up. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_electric_kettle.py TurnOnElectricKettle._check_success;
    # electric_kettle.py ElectricKettle.update_state (switch >= 0.95 latches turned_on, held for
    # 500 steps, then turns off) / get_state
    "TurnOnElectricKettle": (
        "The kettle switches on when its lever is pushed down to at least 95% of its travel. It then "
        "stays on, with the lever held down, for 500 motion steps (25 s at 20 Hz) and switches "
        "itself off. The task counts as complete as soon as the kettle is on. There is no "
        "requirement on where the gripper ends up. Success is checked after every motion step. The "
        "episode ends at the first step where it holds."
    ),
    # robocasa/environments/kitchen/atomic/kitchen_sink.py TurnOnSinkFaucet -> ManipulateSinkFaucet._check_success;
    # sink.py Sink.get_handle_state (water_on iff 0.40 < handle_joint mod 2pi < pi)
    "TurnOnSinkFaucet": (
        "The water counts as on when the faucet's on/off handle is moved more than 0.40 rad (about "
        "23 degrees) from its off position. The task counts as complete as soon as that holds. "
        "Water temperature and spout direction are not checked, and there is no requirement on "
        "where the gripper ends up. Success is checked after every motion step."
    ),
    # ---- composite_seen ----
    # robocasa/environments/kitchen/composite/serving_beverages/deliver_straw.py DeliverStraw._check_success;
    # object_utils.check_obj_in_receptacle(straw, glass_cup, th=0.5: contact AND xy dist < 0.5 m);
    # object_utils.gripper_obj_far(straw, th=0.25)
    "DeliverStraw": (
        "The straw counts as delivered when it is touching the glass cup AND its center is within "
        "50 cm horizontally of the cup's center, which any straw touching the cup satisfies. Being "
        "inside the cup is not separately checked. The task counts as complete only when that holds "
        "AND the gripper's end-effector is more than 25 cm from the straw's center, so the straw must "
        "be released and the gripper moved away. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/toasting_bread/get_toasted_bread.py
    # GetToastedBread._check_success (latches self.toaster_on); toaster.py Toaster.update_state
    # (lever >= 0.90 turns a slot pair on, held 500 steps then pops up), check_slot_contact (slot floor
    # geoms); object_utils.check_obj_in_receptacle(obj, plate; 0.7 x radius); gripper_obj_far(th=0.25)
    "GetToastedBread": (
        "The toaster starts when a lever is pushed to at least 90% of its travel. It then holds the "
        "lever down for 500 motion steps (25 s at 20 Hz) and pops up. Toasting is credited "
        "permanently, with no visible signal, at the first step where the bread touches the floor of "
        "a slot whose lever is held down. Waiting for the pop-up is not checked. The task counts as "
        "complete only when toasting was credited AND the bread is touching the plate with its "
        "center horizontally within 70% of the plate's radius from the plate's center AND the "
        "gripper's end-effector is more than 25 cm from the bread's center."
    ),
    # robocasa/environments/kitchen/composite/brewing/kettle_boiling.py KettleBoiling._check_success
    # (contact with stove, xy dist to a burner site < 0.15, that burner on); stove.py is_burner_on
    # (0.35 rad); object_utils.gripper_obj_far(th=0.25)
    "KettleBoiling": (
        "The task counts as complete only when, for one burner, all of these hold at once: the "
        "kettle is touching the stove, its center is within 15 cm horizontally of that burner, and "
        "that burner's knob is turned more than 0.35 rad (about 20 degrees) from off. Any burner "
        "counts. In addition, the gripper's end-effector must be more than 25 cm from the kettle's "
        "center, so the kettle must be released and the gripper moved away. Success is checked after "
        "every motion step."
    ),
    # robocasa/environments/kitchen/composite/loading_dishwasher/load_dishwasher.py
    # LoadDishwasher._check_success; fixture.py Fixture.is_closed(th=0.05) on the door joint;
    # dishwasher.py Dishwasher.check_rack_contact (contact with rack1 body geoms)
    "LoadDishwasher": (
        "Both dishes named in the instruction must be touching the top rack itself (the rack pulled "
        "out at the start). Resting only on the other dish or on the door does not count. The "
        "dishwasher door must be closed to within 5% of its hinge range. The task counts as complete "
        "only when both conditions hold at the same time. There is no requirement on where the "
        "gripper ends up. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/packing_lunches/pack_identical_lunches.py
    # PackIdenticalLunches._check_success; object_utils.check_obj_in_receptacle (contact AND
    # xy dist < 0.7 x tupperware horizontal_radius); object_utils.gripper_obj_far(th=0.25) per counted item
    "PackIdenticalLunches": (
        "An item counts as in a tupperware only when it is touching that tupperware itself AND its "
        "center is horizontally within 70% of the tupperware's radius from the tupperware's center. "
        "An item resting only on another item does not count. The task counts as complete only when "
        "each tupperware holds exactly one vegetable and one meat counted this way, no item counts "
        "for both tupperwares, AND the gripper's end-effector is more than 25 cm from the center of "
        "each of those four items. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/washing_dishes/pre_soak_pan.py PreSoakPan._check_success;
    # object_utils.obj_inside_of(sink, all 8 bbox corners, th=0.05); sink.py get_handle_state
    # (water_on 0.40 rad); object_utils.gripper_obj_far(th=0.25) for pan and sponge
    "PreSoakPan": (
        "The pan and the sponge each count as in the sink only when the object's whole bounding box "
        "(all eight corners) lies inside the sink basin's space, with at most 5 cm tolerance. The "
        "water counts as on when the faucet handle is moved more than 0.40 rad (about 23 degrees) "
        "from off. The task counts as complete only when both objects are in the sink AND the water "
        "is on AND the gripper's end-effector is more than 25 cm from both the pan's center and the "
        "sponge's center. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/brewing/prepare_coffee.py PrepareCoffee._check_success;
    # coffee_machine.py update_state (any gripper contact with a start button latches _turned_on),
    # check_receptacle_placement_for_pouring (0.04 xy, 0.10 z), gripper_button_far(th=0.15);
    # object_utils.gripper_obj_far(th=0.25)
    "PrepareCoffee": (
        "The coffee machine switches on the moment any part of the gripper touches its start button "
        "and then stays on for the rest of the episode. The order of the steps is not checked. The "
        "mug counts as placed when its center is within 4 cm horizontally and 10 cm vertically of "
        "the cup spot under the dispenser. The task counts as complete only when the machine is on "
        "AND the mug is placed AND the gripper's end-effector is more than 25 cm from the mug's "
        "center AND more than 15 cm from the start button."
    ),
    # robocasa/environments/kitchen/composite/cleaning_sink/rinse_sink_basin.py
    # RinseSinkBasin._check_success (latched washed_loc[3]); sink.py get_handle_state (water_on 0.40 rad;
    # spout_ori center |angle| < pi/6, right pi/6..pi, left pi..2pi - pi/6)
    "RinseSinkBasin": (
        "Progress is recorded internally with no visible signal. At any step where the water is on "
        "(handle moved more than 0.40 rad, about 23 degrees, from off), the spout's current zone is "
        "marked as rinsed: centered (within 30 degrees of straight), turned more than 30 degrees to "
        "one side, or turned more than 30 degrees to the other side. Marks are never cleared. The "
        "task counts as complete at the first step where all three zones have been marked. The "
        "gripper's position is not checked."
    ),
    # robocasa/environments/kitchen/composite/sanitizing_cutting_board/scrub_cutting_board.py
    # ScrubCuttingBoard.update_state (records sponge xy when grasped AND touching board AND >= 0.02 m from
    # every recorded xy) and _check_success (>= 5 records, bbox diagonal >= 0.1 m,
    # gripper_obj_far(sponge, th=0.15)); object_utils.check_obj_grasped (contact AND finger qpos < 0.035)
    "ScrubCuttingBoard": (
        "Scrubbing is counted internally with no visible signal. At each motion step where the "
        "gripper holds the sponge (touching it, fingers not fully open) and the sponge touches the "
        "cutting board, the sponge's position is recorded if it is at least 2 cm horizontally from "
        "every position already recorded. Pressing in one spot therefore does not count. The task "
        "counts as complete only when at least 5 positions are recorded, spanning at least 10 cm "
        "(diagonal of their bounding box), AND the gripper's end-effector is more than 15 cm from "
        "the sponge's center, so the sponge must be released and the gripper moved away."
    ),
    # robocasa/environments/kitchen/composite/frying/searing_meat.py SearingMeat._check_success;
    # stove.py check_obj_location_on_stove(pan, threshold=0.15) == sampled knob (contact, xy < 0.15,
    # burner on 0.35 rad); object_utils.check_obj_in_receptacle(meat, pan, th=0.07);
    # object_utils.gripper_obj_far(meat, th=0.25)
    "SearingMeat": (
        "Only the burner named in the instruction counts. The pan must be touching the stove with "
        "its center within 15 cm horizontally of that burner, AND that burner's knob must be turned "
        "more than 0.35 rad (about 20 degrees) from off. The meat must be touching the pan with its "
        "center within 7 cm horizontally of the pan's center. Meat on the stove but not in the pan "
        "does not count. The gripper's end-effector must also be more than 25 cm from the meat's "
        "center. All must hold at once. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/slicing_meat/set_up_cutting_station.py
    # SetUpCuttingStation._check_success; object_utils.check_obj_in_receptacle (contact AND xy dist
    # < 0.7 x board horizontal_radius) for meat and knife; gripper_obj_far(th=0.25) for knife and board
    "SetUpCuttingStation": (
        "The knife and the meat each count as on the cutting board only when the item is touching "
        "the board AND its center is horizontally within 70% of the board's radius from the board's "
        "center. The task counts as complete only when both are on the board AND the gripper's "
        "end-effector is more than 25 cm from both the knife's center and the cutting board's "
        "center, so the knife must be released and the gripper moved away from the board. Success is "
        "checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/organizing_dishes_and_containers/stack_bowls_cabinet.py
    # StackBowlsCabinet._check_success; object_utils.obj_inside_of(cabinet, 8 corners, th=0.05);
    # check_obj_in_receptacle in both directions (contact AND xy < 0.7 x receptacle radius);
    # gripper_obj_far(th=0.25) for each bowl
    "StackBowlsCabinet": (
        "Each bowl counts as in the cabinet only when its whole bounding box (all eight corners) "
        "lies inside the cabinet's interior space, with at most 5 cm tolerance. The bowls count as "
        "stacked when they touch each other and their centers are horizontally within 70% of the "
        "larger bowl's radius. Either bowl may be on top. The task counts as complete only when both "
        "bowls are in the cabinet AND stacked AND the gripper's end-effector is more than 25 cm from "
        "each bowl's center. Success is checked after every motion step."
    ),
    # robocasa/environments/kitchen/composite/steaming_food/steam_in_microwave.py
    # SteamInMicrowave._check_success; microwave.py Microwave.update_state (start/stop button contact,
    # off whenever is_open th=0.90), is_closed(th=0.005); object_utils.check_obj_in_receptacle
    # (vegetable, bowl; 0.7 x radius); object_utils.obj_inside_of(bowl, microwave, th=0.05)
    "SteamInMicrowave": (
        "The microwave switches on the moment any part of the gripper touches its START button, "
        "unless the door is open 90% or more. It switches off if STOP is touched or the door is "
        "opened 90% or more. Nothing visible changes. The task counts as complete only when the "
        "vegetable touches the bowl with its center horizontally within 70% of the bowl's radius "
        "from the bowl's center, AND the bowl's whole bounding box is inside the microwave (5 cm "
        "tolerance), AND the door is closed to within 0.5% of its range, AND the microwave is on. "
        "The gripper's position is not checked."
    ),
    # robocasa/environments/kitchen/composite/sauteing_vegetables/stir_vegetables.py
    # StirVegetables.update_state (success_time += 1 per qualifying step) / _detect_stirring (xy move
    # > 0.05 cm since previous call, in pot, spatula contact flag set by veg1 first) / _check_success
    # (>= 5); stove.py check_obj_location_on_stove(pot, 0.15) == sampled knob; check_obj_grasped
    "StirVegetables": (
        "Stirring is counted internally with no visible signal. A motion step counts only when all "
        "of these hold. The gripper holds the spatula (touching it, fingers not fully open). The "
        "spatula touches the first-named vegetable. Both vegetables are in the pot (each touching "
        "it, center horizontally within 70% of the pot's radius from its center) and each moved "
        "horizontally more than 0.5 mm since the previous step the spatula was held. The pot "
        "touches the stove within 15 cm of its starting burner, which is still on. The task "
        "completes once 5 such steps (0.25 s at 20 Hz, not necessarily consecutive) accumulate."
    ),
    # robocasa/environments/kitchen/composite/storing_leftovers/store_leftovers_in_bowl.py
    # StoreLeftoversInBowl._check_success; object_utils.check_obj_in_receptacle (0.7 x bowl radius);
    # fridge.py Fridge.check_rack_contact (fridge-compartment shelves >= 0.20 m tall with base z in
    # 0.5..1.5 m, center z in lower 90%, then obj_inside_of th=0.05); gripper_obj_far(bowl, th=0.25)
    "StoreLeftoversInBowl": (
        "The chicken drumstick and the vegetable each count as in the bowl only when touching the "
        "bowl with their center horizontally within 70% of the bowl's radius from its center. The "
        "bowl counts as in the fridge only when its whole bounding box is inside the space of one "
        "main-compartment shelf (5 cm tolerance), with its center in the lower 90% of that shelf's "
        "height. Freezer shelves and drawers do not count. All must hold at once AND the gripper's "
        "end-effector must be more than 25 cm from the bowl's center."
    ),
    # robocasa/environments/kitchen/composite/making_salads/wash_lettuce.py WashLettuce.update_state
    # (washed_time += 1 per step under water) / _check_success (>= 25); sink.py check_obj_under_water
    # (xy dist to water site < lettuce horizontal_radius, z below water site top, water_on 0.40 rad)
    "WashLettuce": (
        "Washing time is counted internally with no visible signal. A motion step counts when the "
        "water is on (handle moved more than 0.40 rad, about 23 degrees, from off), the lettuce's "
        "center is horizontally closer to the water stream's axis than the lettuce's own radius, AND "
        "the lettuce's center is below the top of the water stream. The task completes once 25 such "
        "steps (1.25 s at 20 Hz, not necessarily consecutive) have accumulated. Where the lettuce "
        "rests and where the gripper is are not otherwise checked."
    ),
}


def enabled() -> bool:
    return os.environ.get(ENV, "").strip() not in ("", "0", "false", "no")


def note(robocasa_task: str) -> str | None:
    """The task's success note when notes are enabled, else None."""
    return NOTES.get(robocasa_task) if enabled() else None


def task_state(rs) -> dict:
    """Privileged fixture state for our logs and video caption only, never for the agent."""
    out: dict = {}
    mw = getattr(rs, "microwave", None)
    if mw is not None:
        try:
            out["mw_on"] = bool(mw.get_state()["turned_on"])
        except Exception:  # noqa: BLE001
            pass
    return out
