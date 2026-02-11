output "instance_id" {
  value = aws_instance.platform.id
}

output "instance_public_ip" {
  value = aws_instance.platform.public_ip
}

output "s3_bucket_name" {
  value = aws_s3_bucket.models.id
}

output "s3_bucket_arn" {
  value = aws_s3_bucket.models.arn
}

output "vpc_id" {
  value = aws_vpc.platform.id
}

output "public_subnet_id" {
  value = aws_subnet.public.id
}

output "private_subnet_id" {
  value = aws_subnet.private.id
}

output "security_group_id" {
  value = aws_security_group.platform.id
}

output "iam_role_arn" {
  value = aws_iam_role.platform.arn
}

output "inference_node_id" {
  value = module.inference_node.instance_id
}
