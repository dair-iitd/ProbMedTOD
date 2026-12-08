import os
import json
import asyncio
import aiohttp

from patients import NoisyNotePatient, NotePatient


MAX_ROUNDS = 60
SIMULATE_BATCH_SIZE = 100
DIAGNOSE_BATCH_SIZE = 100
PATIENT_MAX_TOKENS = 8192


def _is_complete_trace(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r") as f:
            trace = json.load(f)
        last_entry = trace[-1]
        return last_entry.get("speaker") == "system" and "ended" in last_entry.get("utterance", "")
    except Exception:
        return False


def _is_valid_ddx(ddx) -> bool:
    if not isinstance(ddx, dict):
        return False
    if not all(isinstance(ddx.get(key), str) for key in ("action", "reasoning", "response")):
        return False
    diagnoses = ddx.get("ddx")
    if not isinstance(diagnoses, list) or len(diagnoses) != 5:
        return False
    return all(
        isinstance(item, dict)
        and isinstance(item.get("diagnosis"), str)
        and isinstance(item.get("justification"), str)
        for item in diagnoses
    )


def _has_valid_diagnosis(path: str) -> bool:
    if not _is_complete_trace(path):
        return False
    try:
        with open(path, "r") as f:
            trace = json.load(f)
        return _is_valid_ddx(trace[-1].get("ddx"))
    except Exception:
        return False


class Simulation:
    """Manages a single simulation run between a patient and a doctor."""

    def __init__(self, patient, doctor, simulation_id, tar_path, run_diagnosis=False):
        self.patient = patient
        self.doctor = doctor
        self.id = simulation_id
        self.tar_path = tar_path
        self.dialogue_history_data = []
        self.run_diagnosis = run_diagnosis

    def _save_trace(self):
        with open(self.tar_path, "w") as f:
            json.dump(self.dialogue_history_data, f, indent=2)

    def check_if_done(self):
        if _is_complete_trace(self.tar_path):
            print(f"[Simulation {self.id}] Already completed. Skipping.")
            return True
        return False

    def restore_simulation(self):
        if not os.path.exists(self.tar_path):
            print(f"[Simulation {self.id}] No checkpoint at {self.tar_path}; starting fresh.")
            return None

        try:
            with open(self.tar_path, "r") as f:
                trace = json.load(f)
        except Exception as e:
            print(f"Resume Failed: {e}")
            return None

        if len(trace) in [0, 1]:
            print(f"Resume Failed: No doctor utterance found in {self.tar_path}")
            return None

        if trace[-1]["speaker"] == "doctor":
            _ = trace.pop()

        patient_message = trace[-1]["utterance"]
        start = trace[-1]["round"]
        history = [(x["speaker"], x["utterance"]) for x in trace]
        dialog_state = trace[-2].get("dialogue_state")
        last_action = trace[-2].get("pol_output")

        self.patient.restore(history=history)
        self.doctor.restore(history=history[:-1], dialog_state=dialog_state, last_action=last_action)
        self.dialogue_history_data = trace

        print("==== Resuming from... ====")
        for x in self.dialogue_history_data:
            print(f"{x['speaker']}: {x['utterance']}")

        return start, patient_message

    async def run(self, resume: bool = False):
        if self.check_if_done():
            return

        start, patient_message = 0, None
        termination_reason = "ongoing"

        if resume:
            res = self.restore_simulation()
            if res is not None:
                start, patient_message = res
                print(f"[Simulation {self.id}] Resuming simulation from round {start}.")

        if patient_message is None:
            print(f"[Simulation {self.id}] Starting...")
            patient_message = self.patient.initiate()
            print(f"[Simulation {self.id}] Patient: {patient_message}")
            self.dialogue_history_data.append(
                {
                    "round": 0,
                    "speaker": "patient",
                    "utterance": patient_message,
                    "nlu_output": None,
                    "pol_output": None,
                    "dialogue_state": None,
                }
            )

        for i in range(start, MAX_ROUNDS):
            print(f"--- Round {i + 1} ---")

            doctor_message, nlu_result, actions, current_dialog_state = await self.doctor.respond(patient_message)
            print(f"[Simulation {self.id}] Doctor: {doctor_message}")

            self.dialogue_history_data.append(
                {
                    "round": i + 1,
                    "speaker": "doctor",
                    "utterance": doctor_message,
                    "nlu_output": nlu_result,
                    "pol_output": actions,
                    "dialogue_state": current_dialog_state,
                }
            )

            if not actions:
                termination_reason = "action generation error"
                break

            if any(x["action"] == "error" for x in actions):
                termination_reason = "model error"
                break

            if any(x["action"] == "nod_prompt_salutations" for x in actions):
                termination_reason = "nod prompt salutations"
                break

            patient_message, reasoning = await self.patient.respond(doctor_message)
            print(f"[Simulation {self.id}] Patient: {patient_message}")

            patient_trace = {
                "round": i + 1,
                "speaker": "patient",
                "utterance": patient_message,
                "nlu_output": None,
                "pol_output": None,
                "dialogue_state": None,
                "reasoning": reasoning,
            }
            missing_strategy = getattr(
                self.patient,
                "last_missing_information_strategy",
                None,
            )
            if missing_strategy is not None:
                patient_trace["missing_information_strategy"] = missing_strategy
            self.dialogue_history_data.append(patient_trace)
            self._save_trace()

        if termination_reason == "ongoing":
            termination_reason = "max rounds reached"

        print(f"[Simulation {self.id}] Terminated: {termination_reason}")
        self.dialogue_history_data.append(
            {
                "round": -1,
                "speaker": "system",
                "utterance": f"Simulation ended: {termination_reason}",
                "nlu_output": None,
                "pol_output": None,
                "dialogue_state": None,
            }
        )

        if self.run_diagnosis:
            ddx = await self.doctor.run_diagnosis()
            print(f"[Simulation {self.id}] Differential Diagnosis: {ddx}")
            self.dialogue_history_data[-1]["ddx"] = ddx

        self._save_trace()
        print(f"[Simulation {self.id}] Dialogue history saved to {self.tar_path}")

    async def rerun_diagnosis(self, source_path=None):
        if _has_valid_diagnosis(self.tar_path):
            print(f"[Simulation {self.id}] Valid target diagnosis found. Skipping.")
            return True

        source_path = source_path or self.tar_path
        if not os.path.exists(source_path):
            print(f"[Simulation {self.id}] Source trace not found: {source_path}")
            return False

        if not _is_complete_trace(source_path):
            print(f"[Simulation {self.id}] Source trace is incomplete: {source_path}")
            return False

        try:
            with open(source_path, "r") as f:
                self.dialogue_history_data = json.load(f)
        except Exception as e:
            print(f"[Simulation {self.id}] Failed to load source trace {source_path}: {e}")
            return False

        history = [
            (x["speaker"], x["utterance"])
            for x in self.dialogue_history_data
            if x["speaker"] in ["patient", "doctor"]
        ]
        last_dialog_state = None
        for x in reversed(self.dialogue_history_data):
            if x.get("dialogue_state") is not None:
                last_dialog_state = x["dialogue_state"]
                break
        self.doctor.restore(history=history, dialog_state=last_dialog_state)

        system_end_index = None
        for index in range(len(self.dialogue_history_data) - 1, -1, -1):
            entry = self.dialogue_history_data[index]
            if entry.get("speaker") == "system" and "ended" in entry.get("utterance", ""):
                system_end_index = index
                break

        if system_end_index is None:
            print(f"[Simulation {self.id}] No completed system entry in source trace: {source_path}")
            return False

        print(f"[Simulation {self.id}] Generating diagnosis from {source_path}...")
        ddx = await self.doctor.run_diagnosis()
        print(f"[Simulation {self.id}] Differential Diagnosis: {ddx}")

        if not _is_valid_ddx(ddx):
            print(f"[Simulation {self.id}] Generated diagnosis is malformed; target was not written.")
            return False

        self.dialogue_history_data[system_end_index]["ddx"] = ddx
        self._save_trace()
        print(f"[Simulation {self.id}] Counterfactual diagnosis saved to {self.tar_path}")
        return True


def _build_simulation(
    case,
    index,
    llm_client,
    doctor_factory,
    tar_path,
    enable_demographics=False,
    patient_type="note",
    patient_seed=0,
):
    if patient_type == "note":
        patient_agent = NotePatient(llm_client, case, max_tokens=PATIENT_MAX_TOKENS)
    elif patient_type == "noisy_note":
        patient_agent = NoisyNotePatient(
            llm_client,
            case,
            max_tokens=PATIENT_MAX_TOKENS,
            strategy_seed=patient_seed + index,
        )
    else:
        raise ValueError(f"Unsupported patient_type: {patient_type}")
    doctor_agent = doctor_factory()
    if enable_demographics:
        doctor_agent.set_patient_age_gender(case.get("AGE"), case.get("SEX"))
    target_file = os.path.join(tar_path, f"{index}.json")
    return Simulation(
        patient_agent,
        doctor_agent,
        simulation_id=index,
        tar_path=target_file,
        run_diagnosis=True,
    )


def _build_diagnosis_simulation(case, index, doctor_factory, tar_path, enable_demographics=False):
    doctor_agent = doctor_factory()
    if enable_demographics:
        doctor_agent.set_patient_age_gender(case.get("AGE"), case.get("SEX"))
    target_file = os.path.join(tar_path, f"{index}.json")
    return Simulation(
        patient=None,
        doctor=doctor_agent,
        simulation_id=index,
        tar_path=target_file,
        run_diagnosis=True,
    )


async def run_simulations(
    llm_client,
    patient_cases,
    doctor_factory,
    tar_path,
    mode="simulate",
    resume=False,
    ids_to_use=None,
    enable_demographics=False,
    source_path=None,
    patient_type="note",
    patient_seed=0,
):
    if mode == "diagnose_only":
        if source_path is None:
            raise ValueError("source_path is required in diagnose_only mode")
        if os.path.realpath(source_path) == os.path.realpath(tar_path):
            raise ValueError("source_path and tar_path must be different in diagnose_only mode")

    os.makedirs(tar_path, exist_ok=True)
    if ids_to_use is not None:
        with open(ids_to_use, "r") as f:
            ids_to_use = json.load(f)
            ids_to_use = [int(x) for x in ids_to_use]

    print("=== Simulation Runner Configuration ===")
    print(f"Mode: {mode}")
    print(f"Resume: {resume}")
    print(f"IDs to Use: {ids_to_use if ids_to_use is not None else 'All'}")
    print(f"Enable Demographics: {enable_demographics}")
    print(f"Patient Type: {patient_type}")
    if patient_type == "noisy_note":
        print(f"Patient Strategy Seed: {patient_seed}")
    if source_path is not None:
        print(f"Source Path: {source_path}")

    if mode == "simulate":
        semaphore = asyncio.Semaphore(SIMULATE_BATCH_SIZE)

        async def _run(sim):
            async with semaphore:
                await sim.run(resume=resume)

        tasks = []
        try:
            for index, case in enumerate(patient_cases):
                if ids_to_use is not None and index not in ids_to_use:
                    continue

                target_file = os.path.join(tar_path, f"{index}.json")
                if _is_complete_trace(target_file):
                    continue

                sim = _build_simulation(
                    case,
                    index,
                    llm_client,
                    doctor_factory,
                    tar_path,
                    enable_demographics=enable_demographics,
                    patient_type=patient_type,
                    patient_seed=patient_seed,
                )
                tasks.append(asyncio.create_task(_run(sim)))

            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    elif mode == "diagnose_only":
        pending = []
        pending_ids = []
        failed_ids = []

        async def _finish_batch():
            results = await asyncio.gather(*pending)
            failed_ids.extend(
                case_id
                for case_id, succeeded in zip(pending_ids, results)
                if not succeeded
            )
            pending.clear()
            pending_ids.clear()

        for index, case in enumerate(patient_cases):
            if ids_to_use is not None and index not in ids_to_use:
                continue

            source_file = os.path.join(source_path, f"{index}.json")
            sim = _build_diagnosis_simulation(
                case,
                index,
                doctor_factory,
                tar_path,
                enable_demographics=enable_demographics,
            )
            pending.append(sim.rerun_diagnosis(source_path=source_file))
            pending_ids.append(index)

            if len(pending) >= DIAGNOSE_BATCH_SIZE:
                await _finish_batch()

        if pending:
            await _finish_batch()

        if failed_ids:
            raise RuntimeError(
                f"Diagnosis generation failed for {len(failed_ids)} cases: {failed_ids[:20]}"
            )
    else:
        raise ValueError(f"Unsupported mode: {mode}")
