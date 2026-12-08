import os
import json
import argparse
import asyncio
from types import SimpleNamespace

from llm_utils import (
    DeepSeekV4ClientWithTools,
    GeminiClientWithOutlines,
    LLMClientWithOutlines,
    XEncoderClient,
)
from simulation_runner import run_simulations
from doctors import (
    InformationGainDoctor,
    NaiveBayesDoctor,
    ZeroShotBayesNetDoctor,
    ZeroShotDoctor,
    ZeroShotRAGDoctor,
)
from hints import (
    OneDiseaseBayesNetV2,
    SearchAgent,
    SymptomNaiveBayes,
)
from understanding import UnderstandingAgent, UnderstandingAgent2

CONCURRENCY = 64


DEFAULTS = {
    "tar_path": "./results",
    "source_path": None,
    "patient_provider": "vLLM",
    "patient_name": "llm-server",
    "patient_type": "note",
    "patient_seed": 0,
    "provider": "openai",
    "model_name": "gpt-4o",
    "enable_thinking": False,
    "doctor_type": "zeroshot",
    "bayesnet_path": None,
    "leak_prob": 0.001,
    "precursor_prior": 0.1,
    "topk": 5,
    "master_list_path": None,
    "use_reranker": False,
    "reranker_url": "http://127.0.0.1:8000",
    "reranker_model": "ncbi/MedCPT-Cross-Encoder",
    "search_type": "index",
    "index_path": None,
    "resume": False,
    "mode": "simulate",
    "disease_path": "diseases.json",
    "temperature": 0.0,
    "max_tokens": 4096,
    "max_num_patients": None,
    "categories_to_extract": None,
    "use_retriever": False,
    "retriever_url": "http://127.0.0.1:8000",
    "retriever_model": "BAAI/bge-m3",
    "ids_to_use": None,
    "enable_demographics": False,
    "min_questions": 5,
    "max_questions": 60,
    "min_information_gain": 0.01,
    "diagnosis_confidence_threshold": 0.95,
    "use_bn_info": False,
}


def _load_json_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("Config file must contain a JSON object")
    return obj


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Medical Interview Simulations.")
    parser.add_argument("--config", type=str, help="Path to a JSON config file.")

    parser.add_argument("--tar_path", type=str)
    parser.add_argument(
        "--source_path",
        type=str,
        help="Completed dialogue directory to read in diagnose_only mode.",
    )
    parser.add_argument("--dataset_path", type=str)

    parser.add_argument("--patient_provider", type=str, choices=["gemini", "openai", "vLLM"])
    parser.add_argument("--patient_name", type=str)
    parser.add_argument("--patient_url", type=str)
    parser.add_argument(
        "--patient_type",
        type=str,
        choices=["note", "noisy_note"],
        help="Patient simulator: closed-world note patient or two-stage noisy note patient.",
    )
    parser.add_argument(
        "--patient_seed",
        type=int,
        help="Seed used to reproducibly sample missing-information strategies.",
    )

    parser.add_argument("--provider", type=str, choices=["gemini", "openai", "vLLM"])
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--doctor_url", type=str)
    parser.add_argument("--enable_thinking", action="store_true", default=argparse.SUPPRESS)

    parser.add_argument(
        "--doctor_type",
        type=str,
        choices=[
            "zeroshot",
            "naive_bayes",
            "bayesnet",
            "info_gain",
            "rag",
            "bayesnet_rag",
        ],
    )
    parser.add_argument("--bayesnet_path", type=str)
    parser.add_argument("--leak_prob", type=float)
    parser.add_argument("--precursor_prior", type=float)
    parser.add_argument("--topk", type=int)
    parser.add_argument("--master_list_path", type=str)
    parser.add_argument("--min_questions", type=int)
    parser.add_argument("--max_questions", type=int)
    parser.add_argument("--min_information_gain", type=float)
    parser.add_argument("--diagnosis_confidence_threshold", type=float)
    parser.add_argument("--use_retriever", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--retriever_url", type=str)
    parser.add_argument("--retriever_model", type=str)

    parser.add_argument("--use_reranker", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--reranker_url", type=str)
    parser.add_argument("--reranker_model", type=str)
    parser.add_argument("--search_type", type=str, choices=["index"])
    parser.add_argument("--index_path", type=str)

    parser.add_argument("--resume", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--mode", type=str, choices=["simulate", "diagnose_only"])

    parser.add_argument("--disease_path", type=str)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max_tokens", type=int)
    parser.add_argument("--max_num_patients", type=int, default=None)
    parser.add_argument("--categories_to_extract", type=str, nargs="+", default=None)

    parser.add_argument("--ids_to_use", type=str, default=None, help="JSON file containing a list of patient case IDs to run (0-indexed). If not provided, all cases will be run.")
    parser.add_argument("--enable_demographics", action="store_true", default=argparse.SUPPRESS, help="Whether to provide patient age and gender to the doctor agent.")
    parser.add_argument("--use_bn_info", action="store_true", default=argparse.SUPPRESS, help="Whether to provide Bayesian Network information to the doctor agent.")

    return parser


def _merge_config_and_cli(args: argparse.Namespace) -> SimpleNamespace:
    cli_values = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    config_values = _load_json_config(args.config) if args.config else {}

    unknown_keys = sorted(set(config_values.keys()) - set(DEFAULTS.keys()) - {"dataset_path", "doctor_url", "patient_url"})
    if unknown_keys:
        raise ValueError(f"Unknown keys in config file: {unknown_keys}")

    merged = dict(DEFAULTS)
    merged.update(config_values)
    merged.update(cli_values)

    if not merged.get("dataset_path"):
        raise ValueError("dataset_path must be provided through --dataset_path or config file")

    if (
        merged["mode"] == "simulate"
        and merged["patient_provider"] == "vLLM"
        and not merged.get("patient_url")
    ):
        raise ValueError("patient_url is required when patient_provider is vLLM")

    if merged["provider"] == "vLLM" and not merged.get("doctor_url"):
        raise ValueError("doctor_url is required when provider is vLLM")

    if merged["mode"] == "diagnose_only" and not merged.get("source_path"):
        raise ValueError("source_path is required when mode is diagnose_only")

    if merged["doctor_type"] in {"naive_bayes", "bayesnet", "info_gain"} and not merged.get("master_list_path"):
        raise ValueError(
            "master_list_path is required for evidence-guided doctor types"
        )

    if merged["doctor_type"] in {"naive_bayes", "bayesnet", "info_gain"} and not merged.get("bayesnet_path"):
        raise ValueError(
            "bayesnet_path is required for naive_bayes, bayesnet and info_gain"
        )

    if merged["min_questions"] < 0:
        raise ValueError("min_questions must be non-negative")
    if merged["max_questions"] < merged["min_questions"]:
        raise ValueError("max_questions must be greater than or equal to min_questions")
    if merged["min_information_gain"] < 0:
        raise ValueError("min_information_gain must be non-negative")
    if not 0 <= merged["diagnosis_confidence_threshold"] <= 1:
        raise ValueError("diagnosis_confidence_threshold must be between 0 and 1")
    if merged["patient_seed"] < 0:
        raise ValueError("patient_seed must be non-negative")

    return SimpleNamespace(**merged)


def _is_deepseek_v4_flash(model_name: str) -> bool:
    """Match the API model ID and the human-readable model name."""
    short_name = str(model_name).rsplit("/", 1)[-1]
    normalized = "".join(
        character for character in short_name.lower()
        if character.isalnum()
    )
    return normalized == "deepseekv4flash"


def get_patient_client(args):
    if args.patient_provider == "gemini":
        raise NotImplementedError(
            "Gemini with Outlines is not implemented yet for the patient, as it requires parsing outlines in the patient's response,"
            " which is non-trivial. Please set use_outlines to false or choose a different provider."
        )

    if args.patient_provider == "openai":
        raise NotImplementedError(
            "OpenAI with Outlines is not implemented yet for the patient, as it requires parsing outlines in the patient's response,"
            " which is non-trivial. Please set use_outlines to false or choose a different provider."
        )

    if args.patient_provider == "vLLM":
        client_type = (
            DeepSeekV4ClientWithTools
            if _is_deepseek_v4_flash(args.patient_name)
            else LLMClientWithOutlines
        )
        print(
            f"Initializing Patient {client_type.__name__}: "
            f"{args.patient_url}"
        )
        return client_type(
            args.patient_url,
            model_name=args.patient_name,
            max_concurrent_requests=CONCURRENCY,
        )

    raise ValueError("Invalid patient_provider")


def get_doctor_client(args):
    if args.provider == "gemini":
        return GeminiClientWithOutlines(
            url=None, model_name=args.model_name, max_concurrent_requests=CONCURRENCY
        )

    if args.provider == "openai":
        raise NotImplementedError(
            "OpenAI with Outlines is not implemented yet, as it requires parsing outlines in the doctor's response,"
            " which is non-trivial. Please set use_outlines to false or choose a different provider."
        )

    if args.provider == "vLLM":
        client_type = (
            DeepSeekV4ClientWithTools
            if _is_deepseek_v4_flash(args.model_name)
            else LLMClientWithOutlines
        )
        print(f"Initializing {client_type.__name__}: {args.doctor_url}")
        return client_type(
            args.doctor_url,
            model_name=args.model_name,
            max_concurrent_requests=CONCURRENCY,
        )

    raise ValueError("Invalid provider")


def load_patient_cases(dataset_path, max_num_patients=None):
    patient_cases = []
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    with open(dataset_path, "r") as f:
        for line in f:
            patient_cases.append(json.loads(line))

    if max_num_patients is not None:
        patient_cases = patient_cases[:max_num_patients]

    print(f"Loaded {len(patient_cases)} patient cases from {dataset_path}.")
    return patient_cases


def _build_understanding_agent(args, pol_client, categories=None):
    extractor_categories = (
        categories if categories is not None else args.categories_to_extract
    )
    if args.use_retriever:
        emb_client = XEncoderClient(args.retriever_url, model_name=args.retriever_model)
        print(f"Initialized retriever with URL: {args.retriever_url} and model: {args.retriever_model}")
        understanding_agent = UnderstandingAgent2(
            master_list_path=args.master_list_path,
            categories=extractor_categories,
            client=pol_client,
            enable_thinking=args.enable_thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            emb_client=emb_client,
        )

    else:
        print("No retriever specified, using standard UnderstandingAgent without retrieval capabilities.")
        understanding_agent = UnderstandingAgent(
            master_list_path=args.master_list_path,
            categories=extractor_categories,
            client=pol_client,
            enable_thinking=args.enable_thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )

    return understanding_agent


def _build_search_agent(args, pol_client):
    search_client = XEncoderClient(args.retriever_url, model_name=args.retriever_model)
    print(f"Initialized search agent with URL: {args.retriever_url} and model: {args.retriever_model}")
    return SearchAgent(
        index_dir=args.index_path,
        top_k=args.topk,
        client=search_client,
        query_client=pol_client,
        enable_thinking=args.enable_thinking,
        temperature=args.temperature,
        max_tokens=1024*8
    )


def _build_doctor_factory(args, pol_client):
    if args.doctor_type == "zeroshot":
        kwargs = dict(
            pol_client=pol_client,
            enable_thinking=args.enable_thinking,
            disease_path=args.disease_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

        return lambda: ZeroShotDoctor(**kwargs)

    if args.doctor_type in {"bayesnet"}:
        understanding_agent = _build_understanding_agent(args, pol_client)

        bayes_net = OneDiseaseBayesNetV2(
            path=args.bayesnet_path,
            leak_prob=args.leak_prob,
            precursor_prior=args.precursor_prior,
            topk=args.topk,
        )

        return lambda: ZeroShotBayesNetDoctor(
            pol_client, bayes_net,
            extractor=understanding_agent,
            enable_thinking=args.enable_thinking,
            disease_path=args.disease_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            categories_to_extract=args.categories_to_extract,
            use_bn_info=args.use_bn_info
        )

    if args.doctor_type == "naive_bayes":
        naive_bayes = SymptomNaiveBayes(
            path=args.bayesnet_path,
            missing_likelihood=args.leak_prob,
            topk=args.topk,
        )
        understanding_agent = _build_understanding_agent(
            args,
            pol_client,
            categories=["symptom"],
        )
        return lambda: NaiveBayesDoctor(
            pol_client,
            naive_bayes,
            extractor=understanding_agent,
            enable_thinking=args.enable_thinking,
            disease_path=args.disease_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            categories_to_extract=["symptom"],
        )

    if args.doctor_type == "info_gain":
        understanding_agent = _build_understanding_agent(args, pol_client)
        bayes_net = OneDiseaseBayesNetV2(
            path=args.bayesnet_path,
            leak_prob=args.leak_prob,
            precursor_prior=args.precursor_prior,
            topk=args.topk,
        )
        return lambda: InformationGainDoctor(
            pol_client,
            bayes_net,
            extractor=understanding_agent,
            enable_thinking=args.enable_thinking,
            disease_path=args.disease_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            categories_to_extract=args.categories_to_extract,
            min_questions=args.min_questions,
            max_questions=args.max_questions,
            min_information_gain=args.min_information_gain,
            diagnosis_confidence_threshold=args.diagnosis_confidence_threshold,
        )

    if args.doctor_type == "bayesnet_rag":
        understanding_agent = _build_understanding_agent(args, pol_client)
        search_agent = _build_search_agent(args, pol_client)

        bayes_net = OneDiseaseBayesNetV2(
            path=args.bayesnet_path,
            leak_prob=args.leak_prob,
            precursor_prior=args.precursor_prior,
            topk=args.topk,
        )

        return lambda: ZeroShotBayesNetDoctor(
            pol_client, bayes_net,
            extractor=understanding_agent,
            enable_thinking=args.enable_thinking,
            disease_path=args.disease_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            categories_to_extract=args.categories_to_extract,
            search_agent=search_agent,
            use_bn_info=args.use_bn_info
        )

    if args.doctor_type == "rag":
        search_agent = _build_search_agent(args, pol_client)
        return lambda: ZeroShotRAGDoctor(
            pol_client=pol_client, 
            disease_path=args.disease_path,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            enable_thinking=args.enable_thinking,
            search_agent=search_agent
        )

    raise ValueError(f"Unsupported doctor_type: {args.doctor_type}")


async def run(args):
    patient_client = get_patient_client(args) if args.mode == "simulate" else None
    doctor_client = get_doctor_client(args)
    patient_cases = load_patient_cases(args.dataset_path, args.max_num_patients)
    doctor_factory = _build_doctor_factory(args, doctor_client)

    await run_simulations(
        llm_client=patient_client,
        patient_cases=patient_cases,
        doctor_factory=doctor_factory,
        tar_path=args.tar_path,
        mode=args.mode,
        resume=args.resume,
        ids_to_use=args.ids_to_use,
        enable_demographics=args.enable_demographics,
        source_path=args.source_path,
        patient_type=getattr(args, "patient_type", "note"),
        patient_seed=getattr(args, "patient_seed", 0),
    )


def main():
    parser = _build_parser()
    args = parser.parse_args()
    merged_args = _merge_config_and_cli(args)

    print(f"Running {merged_args.doctor_type} simulations in mode={merged_args.mode}...")
    asyncio.run(run(merged_args))


if __name__ == "__main__":
    main()
