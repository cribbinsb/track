"""Eval orchestration: the multiprocess work queue path, the optional
backend batch path, and track_test()."""
import copy
import datetime
import logging
import os
import pickle
import time
import src.util as util
import src.core.trackset as ts
import src.tracker.factory as tracker_factory
import src.tracker.run as tracker_run

from src.eval.metrics import score_tracksets
from src.eval.report import _write_eval_summary_json, display_results



def track_test_work_fn(params, mpwq_context, mpwq_progress_fn):
    logging.debug("Running here")
    trackset=ts.TrackSet()
    trackset_gt=ts.TrackSet(params["ds_path"])
    logging.debug(f"import create")
    tracker_run.import_create(trackset, trackset_gt,
                           track_min_interval=params["min_interval"],
                           display=params["display"],
                           config_file=params["config"],
                           params=params,
                           mpwq_context=mpwq_context,
                           mpwq_progress_fn=mpwq_progress_fn,
                           # a real compute cap: the tracker never sees frames
                           # past it. compute_metrics caps scoring at the same value.
                           end_time=(100000 if params.get("max_duration_is_default")
                                     else params.get("max_duration", 100000)))
    result=score_tracksets(trackset_gt, trackset, params)

    del trackset
    del trackset_gt
    logging.debug(f"set entry")
    entry={"params":params,
           "result":result,
           "time":datetime.datetime.now()}

    logging.debug(f"done")
    return entry



def on_result_callback(mpwq_context, result):
    cache=True
    ds_key=result["params"]["ds_key"]
    if "no_cache" in mpwq_context["config"]["datasets"][ds_key]:
        if mpwq_context["config"]["datasets"][ds_key]["no_cache"]==True:
            cache=False
    if cache is True and mpwq_context["resultfile"] is not None:
        mpwq_context["cached_results"].append(result)
        util.save_atomic_pickle(mpwq_context["cached_results"], mpwq_context["resultfile"])
        #logging.info(f"Saved {len(mpwq_context["cached_results"])} cached results")

def _tracker_config(params):
    config=params["config"]
    return util.load_dictionary(config) if isinstance(config, str) else config


def _finish(config, output_results, columns, num_tests, start_time):
    for o in output_results:
        if "time" in o:
            o["result"]["time"]=(datetime.datetime.now()-o["time"]).total_seconds()
        if "group" in config["datasets"][o["params"]["ds_key"]]:
            o["group"]=config["datasets"][o["params"]["ds_key"]]["group"]
    results2=display_results(config, output_results, columns, config["sort_key"])
    elapsed=time.time()-start_time
    _write_eval_summary_json(config, output_results, results2, elapsed)
    print(f"All done: Evaluated {num_tests} tests in {util.timestr(elapsed)}")
    return results2


def track_test(config, split=None, desc="track test"):
    start_time=time.time()
    if isinstance(config, str):
        config=util.load_dictionary(config)

    if "framerates" in config:
        expanded_tests={}
        for t in config["tests"]:
            c=config["tests"][t]
            if "min_interval" in c:
                expanded_tests[t]=c
                continue
            for f in config["framerates"]:
                t_fr=copy.deepcopy(c)
                if f<0:
                    t_fr["min_interval"]=f
                else:
                    t_fr["min_interval"]=1/(f+0.01)
                expanded_tests[t+f", {f}fps"]=t_fr
        config["tests"]=expanded_tests

    resultfile=None
    if "results_cache_file" in config:
        resultfile=config["results_cache_file"]
    num_workers=util.resolve_num_workers(config["num_workers"])
    cached_results=[]
    if resultfile is not None and os.path.isfile(resultfile):
        with open(resultfile, 'rb') as handle:
            cached_results = pickle.load(handle)

    datasets=config["datasets"]
    tests=config["tests"]
    columns=config["columns"]
    output_results=[]

    # Optional family allow-list. Absent/empty => use all families.
    include_families=config.get("include_families")
    if isinstance(include_families,str):
        include_families=[f.strip() for f in include_families.split(",") if f.strip()]
    if include_families:
        include_families=set(include_families)

    tests_to_run=[]

    for _,ds_key in enumerate(datasets):
        dataset=datasets[ds_key]
        if include_families and dataset.get("family") not in include_families:
            continue
        if split is not None:
            if "split" in dataset:
                if dataset["split"]!=split:
                    continue
        for test_key in tests:
            result=None
            for r in cached_results:
                if r["params"]["test_key"]==test_key and r["params"]["ds_key"]==ds_key:
                    if "regenerate" in datasets[ds_key] and datasets[ds_key]["regenerate"]==True:
                        r["params"]["need_regenerate"]=True
                        continue
                    if "regenerate" in tests[test_key] and tests[test_key]["regenerate"]==True:
                        r["params"]["need_regenerate"]=True
                        continue
                    result=r
            if result is None:

                test=tests[test_key]
                params={}
                for p in test:
                    params[p]=test[p]
                if not "max_duration" in params:
                    params["max_duration"]=1000
                    # default for the metrics window only, not a media cap
                    params["max_duration_is_default"]=True
                # copy some parameters from top level to each test config
                params_to_copy=["eval_rate_divisor", "eval_min_framerate", "min_person_height",
                                "classes", "classes_for_det_map", "fitness_weights"]
                for p in params_to_copy:
                    if p in config:
                        params[p]=config[p]
                # Every per-dataset key outside the reserved set rides into
                # params and so into the tracker config: this is how
                # `stream_hint: bodycam` reaches the backend.
                reserved={"path","split","group","family","regenerate","no_cache"}
                for k,v in dataset.items():
                    if k not in reserved:
                        params[k]=v
                params["ds_path"]=dataset["path"]
                params["display"]=f"{len(tests_to_run):02d}: "+ds_key+"/"+test_key
                params["ds_key"]=ds_key
                params["test_key"]=test_key

                tests_to_run.append(params)
            else:
                output_results.append(result)


    # Do not sort by clip size: that puts the clips with the largest GT
    # files into memory together.

    # batch_streams: N hands every test to the backend's run_batch(), for
    # runtimes that can track many clips on one loaded engine. Without the
    # key, or without a run_batch, each clip goes through the work queue.
    if config.get("batch_streams") and tests_to_run:
        backends=[tracker_factory.load_backend(_tracker_config(p)) for p in tests_to_run]
        if len(set(backends))==1 and hasattr(backends[0], "run_batch"):
            output_results.extend(backends[0].run_batch(tests_to_run, int(config["batch_streams"])))
            return _finish(config, output_results, columns, len(tests_to_run), start_time)
        logging.warning("batch_streams is set but the tracker backend has no run_batch(); using the work queue")

    cached_results_new=[r for r in cached_results if "need_regenerate" not in r["params"]]
    logging.info(f"cached results {len(cached_results)}; deleting {len(cached_results)-len(cached_results_new)} need to run {len(tests_to_run)} tests")
    cached_results=cached_results_new

    on_result_context={"cached_results": cached_results,
                       "config":config,
                       "resultfile": resultfile}

    results = util.mp_workqueue_run(tests_to_run,
                                     track_test_work_fn,
                                     num_workers=num_workers,
                                     desc=desc,
                                     result_callback_context=on_result_context,
                                     result_callback=on_result_callback)

    for entry in results:
        output_results.append(entry)

    return _finish(config, output_results, columns, len(tests_to_run), start_time)
