###############################################################################
# AI Inference Platform — Terraform (LocalStack)
# Adapted from 03.02 for the full capstone platform
###############################################################################

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region                      = var.region
  access_key                  = "test"
  secret_key                  = "test"
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true

  endpoints {
    ec2 = var.localstack_endpoint
    s3  = var.localstack_endpoint
    iam = var.localstack_endpoint
  }
}

# ---------------------------------------------------------------------------
# Networking
# ---------------------------------------------------------------------------

resource "aws_vpc" "platform" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags = { Name = "platform-vpc-${var.environment}" }
}

resource "aws_subnet" "public" {
  vpc_id                  = aws_vpc.platform.id
  cidr_block              = var.public_subnet_cidr
  availability_zone       = "${var.region}a"
  map_public_ip_on_launch = true
  tags = { Name = "platform-public-${var.environment}" }
}

resource "aws_subnet" "private" {
  vpc_id            = aws_vpc.platform.id
  cidr_block        = var.private_subnet_cidr
  availability_zone = "${var.region}b"
  tags = { Name = "platform-private-${var.environment}" }
}

resource "aws_internet_gateway" "igw" {
  vpc_id = aws_vpc.platform.id
  tags   = { Name = "platform-igw-${var.environment}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.platform.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.igw.id
  }
  tags = { Name = "platform-public-rt-${var.environment}" }
}

resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}

# ---------------------------------------------------------------------------
# Security Group — platform services
# ---------------------------------------------------------------------------

resource "aws_security_group" "platform" {
  name        = "platform-sg-${var.environment}"
  description = "AI Inference Platform security group"
  vpc_id      = aws_vpc.platform.id

  # SSH
  ingress { from_port = 22;    to_port = 22;    protocol = "tcp"; cidr_blocks = ["0.0.0.0/0"] }
  # API Gateway
  ingress { from_port = 8000;  to_port = 8000;  protocol = "tcp"; cidr_blocks = ["0.0.0.0/0"] }
  # Traefik dashboard
  ingress { from_port = 8080;  to_port = 8080;  protocol = "tcp"; cidr_blocks = [var.vpc_cidr] }
  # Ollama
  ingress { from_port = 11434; to_port = 11434; protocol = "tcp"; cidr_blocks = [var.vpc_cidr] }
  # Grafana
  ingress { from_port = 3000;  to_port = 3000;  protocol = "tcp"; cidr_blocks = ["0.0.0.0/0"] }
  # Prometheus
  ingress { from_port = 9090;  to_port = 9090;  protocol = "tcp"; cidr_blocks = [var.vpc_cidr] }

  egress { from_port = 0; to_port = 0; protocol = "-1"; cidr_blocks = ["0.0.0.0/0"] }

  tags = { Name = "platform-sg-${var.environment}" }
}

# ---------------------------------------------------------------------------
# IAM
# ---------------------------------------------------------------------------

resource "aws_iam_role" "platform" {
  name = "platform-role-${var.environment}"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "s3_access" {
  name = "platform-s3-access"
  role = aws_iam_role.platform.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
      Resource = ["${aws_s3_bucket.models.arn}", "${aws_s3_bucket.models.arn}/*"]
    }]
  })
}

resource "aws_iam_instance_profile" "platform" {
  name = "platform-profile-${var.environment}"
  role = aws_iam_role.platform.name
}

# ---------------------------------------------------------------------------
# Compute — single GPU instance for the platform
# ---------------------------------------------------------------------------

resource "aws_instance" "platform" {
  ami                    = var.ami_id
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.public.id
  vpc_security_group_ids = [aws_security_group.platform.id]
  iam_instance_profile   = aws_iam_instance_profile.platform.name

  tags = {
    Name        = "platform-server-${var.environment}"
    Environment = var.environment
    Project     = "ai-inference-platform"
  }
}

# ---------------------------------------------------------------------------
# S3 — model artifact storage
# ---------------------------------------------------------------------------

resource "aws_s3_bucket" "models" {
  bucket = "platform-models-${var.environment}"
  tags   = { Name = "platform-models-${var.environment}" }
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration { status = "Enabled" }
}

# ---------------------------------------------------------------------------
# Inference Node Module (reusable)
# ---------------------------------------------------------------------------

module "inference_node" {
  source        = "./modules/inference-node"
  instance_type = var.instance_type
  ami_id        = var.ami_id
  gpu_count     = var.gpu_count
  model_name    = var.model_name
  environment   = var.environment
  vpc_id        = aws_vpc.platform.id
  subnet_id     = aws_subnet.public.id
  vpc_cidr      = var.vpc_cidr
}
