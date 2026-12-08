import re
import json
import uuid
import numpy as np
from .slots import build_slot_identification_output_model, build_slot_identification_prompt
from .values import build_slot_value_output_model, build_slot_value_prompt
from llm_utils import LLMClientWithOutlines, XEncoderClient, GeminiClientWithOutlines


class UnderstandingAgent(object):
    def __init__(
        self,
        master_list_path: str,
        enable_synonyms: bool = False,
        categories: list = None,
        client: LLMClientWithOutlines = None,
        enable_thinking: bool = False,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ):
        with open(master_list_path, "r") as f:
            data = json.load(f)
        print("Loaded master list from", master_list_path)

        master_lists = dict()
        covered_nodes = set()
        for jj, ee in enumerate(data):
            if categories and ee['type'] not in categories:
                continue
            if ee['type'] not in master_lists:
                master_lists[ee['type']] = []
            if (ee['type'], ee['name']) in covered_nodes:
                print(f"⚠️ Warning: Duplicate node '{ee['name']}' in category '{ee['type']}' found in master list. Skipping duplicate.")
                continue
            covered_nodes.add((ee['type'], ee['name']))
            tmp = {"name": ee['name']}
            master_lists[ee['type']].append(tmp)

        print("Categories in master list:", list(master_lists.keys()))

        # assert all(cat in master_lists for cat in ALLOWED_CATEGORIES), "Some categories missing in master list!"
        self.master_lists = master_lists
        self.client = client
        self._session_id = str(uuid.uuid4())
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.temperature = temperature
        print("Extractor will use synonyms in master list:", enable_synonyms)

        # TYPES
        self.SLOT_IDENTIFICATION_OUTPUT_TYPE = build_slot_identification_output_model(list(self.master_lists.keys()))
        self.SLOT_VALUE_OUTPUT_TYPES = {
            cat: build_slot_value_output_model(cat, [node['name'] for node in self.master_lists[cat]])
            for cat in self.master_lists
        }

    async def _extract_slots(self, doctor_uttr: str, patient_uttr: str) -> list:
        prompt = build_slot_identification_prompt(doctor_uttr, patient_uttr, list(self.master_lists.keys()))
        messages = [{"role": "user", "content": prompt}]
        output = await self.client.generate_with_retries(
            messages, output_type=self.SLOT_IDENTIFICATION_OUTPUT_TYPE,
            max_tokens=self.max_tokens, temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            session_id=self._session_id,
        )
        if output is None:
            print("Failed to get output from router after multiple attempts.")
            return []

        return output.discussed_slots

    def _get_slot_value_output_type(self, slot, node_list):
        return self.SLOT_VALUE_OUTPUT_TYPES[slot]

    async def _extract_slot_values(self, slot, doctor_uttr: str, patient_uttr: str, node_list: list = None) -> list:
        prompt = build_slot_value_prompt(slot, doctor_uttr, patient_uttr, node_list)
        messages = [{"role": "user", "content": prompt}]
        output_type = self._get_slot_value_output_type(slot, node_list)
        output = await self.client.generate_with_retries(
            messages, output_type=output_type,
            max_tokens=self.max_tokens, temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            session_id=self._session_id,
        )
        if output is None:
            print(f"Failed to get output for slot '{slot}' after multiple attempts.")
            return None
        return {
            slot: {
                "positive": output.positive_or_confirmed_values,
                "negative": output.negative_or_denied_values,
            }
        }

    async def get_state(self, history: list, categories_to_extract: list = None):
        assert history[-1][0] == 'patient' and history[-2][0] == 'doctor', (
            "Last two turns must be doctor and patient for turn-level extraction."
        )
        doctor_uttr = history[-2][1]
        patient_uttr = history[-1][1]

        if categories_to_extract is None:
            categories_to_extract = await self._extract_slots(doctor_uttr, patient_uttr)
            if not categories_to_extract:
                return dict()

        state = dict()
        for cat in categories_to_extract:
            if cat not in self.master_lists:
                print(f"⚠️ Warning: Ignoring unknown category '{cat}' from router output.")
                continue

            node_list = [node['name'] for node in self.master_lists[cat]]
            slot_values = await self._extract_slot_values(cat, doctor_uttr, patient_uttr, node_list)
            if slot_values is not None:
                state.update(slot_values)

        return state


class UnderstandingAgent2(UnderstandingAgent):
    def __init__(
        self,
        master_list_path: str,
        enable_synonyms: bool = False,
        categories: list = None,
        client: LLMClientWithOutlines = None,
        emb_client: XEncoderClient = None,
        enable_thinking: bool = False,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ):
        super().__init__(
            master_list_path, enable_synonyms, categories, client,
            enable_thinking, max_tokens, temperature
        )
        self.emb_client = emb_client
        self.master_list_embeddings = None
        self.top_k = 20
        self.init_embeddings()

    def _get_slot_value_output_type(self, slot, node_list):
        assert node_list, f"No nodes retrieved for slot '{slot}'"
        return build_slot_value_output_model(slot, node_list)

    def init_embeddings(self):
        self.master_list_embeddings = dict()
        for cat in self.master_lists:
            ttexts = []
            for node in self.master_lists[cat]:
                node_id = node['name']
                ttexts.append(node_id)
            tembeddings = self.emb_client.sync_embed(ttexts)
            self.master_list_embeddings[cat] = {
                "nodes": ttexts,
                "embeddings": tembeddings
            }

    async def _retrieve_nodes(self, doctor_uttr: str, patient_uttr: str, slots: list[str]):
        text = doctor_uttr + " " + patient_uttr
        text_emb = self.emb_client.sync_embed([text])[0]

        results = dict()
        for slot in slots:
            sims = np.dot(self.master_list_embeddings[slot]['embeddings'], text_emb)    
            top_indices = np.argsort(sims)[::-1][:self.top_k]
            retnodes = [self.master_list_embeddings[slot]['nodes'][idx] for idx in top_indices]
            results[slot] = retnodes

        return results

    async def get_state(self, history, categories_to_extract = None):
        assert self.master_list_embeddings is not None, "Master list embeddings not initialized"
        assert history[-1][0] == 'patient' and history[-2][0] == 'doctor', (
            "Last two turns must be doctor and patient for turn-level extraction."
        )
        doctor_uttr = history[-2][1]
        patient_uttr = history[-1][1]

        if categories_to_extract is None:
            categories_to_extract = await self._extract_slots(doctor_uttr, patient_uttr)
            if not categories_to_extract:
                return dict()

        retrieved_nodes = await self._retrieve_nodes(history[-2][1], history[-1][1], categories_to_extract)
        state = dict()
        for cat, node_list in retrieved_nodes.items():
            if cat not in self.master_lists:
                print(f"⚠️ Warning: Ignoring unknown category '{cat}' from router output.")
                continue
            assert len(set(node_list)) == len(node_list), "Duplicate nodes in retrieved list"
            slot_values = await self._extract_slot_values(cat, doctor_uttr, patient_uttr, node_list)
            if slot_values is not None:
                state.update(slot_values)

        return state
