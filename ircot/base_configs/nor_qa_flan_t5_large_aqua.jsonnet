# AQuA has no external retrieval corpus, so this configuration uses the same
# four-shot CoT protocol as self-consistency without IRCoT retrieval steps.
local dataset = "aqua";
local valid_qids = ["aqua-paper-14-01", "aqua-paper-14-02", "aqua-paper-14-03", "aqua-paper-14-04"];
local prompt_reader_args = {
    "filter_by_key_values": {
        "qid": valid_qids
    },
    "order_by_key": "qid",
    "estimated_generation_length": 1024,
    "shuffle": false,
    "model_length_limit": 6000,
    "tokenizer_model_name": "google/flan-t5-large",
};

{
    "start_state": "generate_question",
    "end_state": "[EOQ]",
    "models": {
        "generate_question": {
            "name": "copy_question",
            "next_model": "generate_answer",
            "eoq_after_n_calls": 1,
            "end_state": "[EOQ]",
        },
        "generate_answer": {
            "name": "llmqa",
            "next_model": "extract_answer",
            "prompt_file": "prompts/" + dataset + "/no_context_cot_qa_flan_t5.txt",
            "question_prefix": "Answer the following question by reasoning step-by-step.\n",
            "prompt_reader_args": prompt_reader_args,
            "end_state": "[EOQ]",
            "gen_model": "llm_api",
            "model_name": "google/flan-t5-large",
            "model_tokens_limit": 6000,
            "max_length": 1024,
            "add_context": false,
        },
        "extract_answer": {
            "name": "answer_extractor",
            "query_source": "last_answer",
            "regex": "(?i).* answer is:? \\(?([A-E])\\)?.*",
            "match_all_on_failure": true,
            "remove_last_fullstop": true,
        }
    },
    "reader": {
        "name": "multi_para_rc",
        "add_paras": false,
        "add_gold_paras": false,
        "add_pinned_paras": false,
    },
    "prediction_type": "choice",
}
