# ─── Taskforce Terraform — CPU-Optimized Infrastructure ───────────────────────
terraform {
  required_version = ">= 1.7"
  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0"
    }
  }
}

provider "docker" {}

# ── Variables ──────────────────────────────────────────────────────────────────
variable "cpu_cores" {
  description = "Number of CPU cores to allocate per service"
  type        = number
  default     = 4
}

variable "memory_gb" {
  description = "Memory in GB per service"
  type        = number
  default     = 8
}

variable "model_volume_size" {
  description = "Model weights volume size in GB"
  type        = number
  default     = 50
}

# ── Network ────────────────────────────────────────────────────────────────────
resource "docker_network" "taskforce" {
  name   = "taskforce-network"
  driver = "bridge"
}

# ── Volumes ────────────────────────────────────────────────────────────────────
resource "docker_volume" "model_weights" {
  name = "taskforce-model-weights"
}

resource "docker_volume" "chroma_data" {
  name = "taskforce-chroma-data"
}

resource "docker_volume" "redis_data" {
  name = "taskforce-redis-data"
}

# ── ChromaDB ───────────────────────────────────────────────────────────────────
resource "docker_container" "chromadb" {
  name  = "taskforce-chromadb"
  image = "chromadb/chroma:latest"

  networks_advanced {
    name = docker_network.taskforce.name
  }

  ports {
    internal = 8001
    external = 8001
  }

  volumes {
    volume_name    = docker_volume.chroma_data.name
    container_path = "/chroma/chroma"
  }

  env = [
    "ANONYMIZED_TELEMETRY=false",
    "CHROMA_SERVER_HOST=0.0.0.0"
  ]

  memory = var.memory_gb * 512
  cpu_shares = var.cpu_cores * 256
}

# ── Redis ──────────────────────────────────────────────────────────────────────
resource "docker_container" "redis" {
  name  = "taskforce-redis"
  image = "redis:7-alpine"

  networks_advanced {
    name = docker_network.taskforce.name
  }

  ports {
    internal = 6379
    external = 6379
  }

  volumes {
    volume_name    = docker_volume.redis_data.name
    container_path = "/data"
  }

  command = [
    "redis-server",
    "--appendonly", "yes",
    "--maxmemory", "2gb",
    "--maxmemory-policy", "allkeys-lru"
  ]
}

# ── Outputs ────────────────────────────────────────────────────────────────────
output "chromadb_url" {
  value = "http://localhost:8001"
}

output "redis_url" {
  value = "redis://localhost:6379"
}
