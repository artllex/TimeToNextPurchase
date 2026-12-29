import os
import sys
import pendulum
from airflow import DAG
from airflow.utils.dates import days_ago
from airflow.models import Variable
from airflow.models.baseoperator import chain
from kubernetes.client import models as k8s
from airflow.models.param import Param
from airflow.providers.cncf.kubernetes.operators.kubernetes_pod import (
    KubernetesPodOperator
    )

# Default envs paths
os.environ["PYTHONPATH"] = (
    os.environ["AIRFLOW_TOOLS_DIR"] + os.pathsep +
    os.environ.get("PYTHONPATH", "")
    )
sys.path = os.environ["PYTHONPATH"].split(":") + sys.path

from envs import (
    get_default_env, 
    #get_default_k8s_config, 
    get_default_k8s_config_custom, 
    get_arguments
    )

#%% GIT CONNECTION
repo_name = os.environ["MODEL_REPO_NAME"]
url = Variable.get("model_repository_url")




branch = "main"
owner = os.environ["MODEL_OWNER"]

default_env = get_default_env()
default_env.update(
    {
        "__WP_OWNER": owner,
        "__WP_TECHNICAL_OWNER": owner,
        "GIT_REPO_URL": url,
        "GIT_REPO_NAME": repo_name,
        "GIT_BRANCH": branch,
    }
)

#%% DAG definition
dag = DAG(
    dag_id="dtprd_model_powrotu_dag_prod",
    schedule_interval="0 9 * * *",  # codziennie o 9:00
    start_date=days_ago(1),
    tags=["model_powrotu", "python", "data_products"],
    concurrency=30,
    )

args_for_task = (url, repo_name, branch)
image = os.environ["MODEL_IMAGE"]

# ---------- RETURN MODEL ----------
args_for_task_return = get_arguments(
    *args_for_task,
    "Data_Products/model_powrotu/predict_return_model.py"
    )

container_resources_return = k8s.V1ResourceRequirements(
    requests={
        "cpu": "1500m",
        "memory": "24Gi",            # było 16Gi
        "ephemeral-storage": "10Gi", # na /tmp, staging, itp.
        "nvidia.com/gpu": "0",
    },
    limits={
        "cpu": "2000m",
        "memory": "32Gi",            # było 16Gi
        "ephemeral-storage": "30Gi", # limit plików tymczasowych
        "nvidia.com/gpu": "0",
    },
)

#default_k8s_config = get_default_k8s_config(owner, "Python")
k8s_cfg_return = get_default_k8s_config_custom(owner, "Python", image)
k8s_cfg_return.update(
    {
        "arguments": args_for_task_return,
        "container_resources": container_resources_return,
    }
)

predict_return_model = KubernetesPodOperator(
    **k8s_cfg_return,
    task_id="predict_return_model",
    name="predict_return_model",
    env_vars=default_env,
    dag=dag
)

# ---------- TIME MODEL ----------
args_for_task_time = get_arguments(
    *args_for_task,
    "Data_Products/model_powrotu/predict_time_model.py",
    )
container_resources_time = k8s.V1ResourceRequirements(
    requests={
        "cpu": "1500m",
        "memory": "24Gi",            # było 16Gi
        "ephemeral-storage": "10Gi", # na /tmp, staging, itp.
        "nvidia.com/gpu": "0",
    },
    limits={
        "cpu": "2000m",
        "memory": "32Gi",            # było 16Gi
        "ephemeral-storage": "30Gi", # limit plików tymczasowych
        "nvidia.com/gpu": "0",
    },
)

k8s_cfg_time = get_default_k8s_config_custom(owner, "Python", image)
k8s_cfg_time.update(
    {
        "arguments": args_for_task_time,
        "container_resources": container_resources_time,
    }
)

predict_time_model = KubernetesPodOperator(
    **k8s_cfg_time,
    task_id="predict_time_model",
    name="predict_time_model",
    env_vars=default_env,
    dag=dag,
)
# Brak chain() – oba taski startują równolegle



