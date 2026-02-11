resource "aws_security_group" "inference" {
  name        = "inference-sg-${var.model_name}-${var.environment}"
  description = "Inference node security group"
  vpc_id      = var.vpc_id

  ingress { from_port = 22;    to_port = 22;    protocol = "tcp"; cidr_blocks = [var.vpc_cidr] }
  ingress { from_port = 11434; to_port = 11434; protocol = "tcp"; cidr_blocks = [var.vpc_cidr] }
  egress  { from_port = 0;     to_port = 0;     protocol = "-1";  cidr_blocks = ["0.0.0.0/0"] }

  tags = { Name = "inference-sg-${var.model_name}-${var.environment}" }
}

resource "aws_iam_role" "inference" {
  name = "inference-role-${var.model_name}-${var.environment}"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_instance_profile" "inference" {
  name = "inference-profile-${var.model_name}-${var.environment}"
  role = aws_iam_role.inference.name
}

resource "aws_instance" "inference" {
  ami                    = var.ami_id
  instance_type          = var.instance_type
  subnet_id              = var.subnet_id
  vpc_security_group_ids = [aws_security_group.inference.id]
  iam_instance_profile   = aws_iam_instance_profile.inference.name

  tags = {
    Name        = "inference-${var.model_name}-${var.environment}"
    Model       = var.model_name
    GPUs        = var.gpu_count
    Environment = var.environment
  }
}
