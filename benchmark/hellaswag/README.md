## Run benchmark

### Benchmark sglang
```
python -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf --port 30000
```

```
python3 bench_sglang.py --data-path /path/to/hellaswag.jsonl --num-questions 200
```

Supply a local JSONL dataset you have permission to use. The first
`--num-shots` rows are demonstrations, and scoring starts at the next row.
The run scores at most `--num-questions` of the remaining rows and records
the actual request count.
