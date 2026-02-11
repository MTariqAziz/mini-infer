variable "instance_type" {
  type    = string
  default = "g4dn.xlarge"
}

variable "ami_id" {
  type = string
}

variable "gpu_count" {
  type    = number
  default = 1
}

variable "model_name" {
  type = string
}

variable "environment" {
  type = string
}

variable "vpc_id" {
  type = string
}

variable "subnet_id" {
  type = string
}

variable "vpc_cidr" {
  type    = string
  default = "10.0.0.0/16"
}
