output "instance_id" {
  value = aws_instance.inference.id
}

output "public_ip" {
  value = aws_instance.inference.public_ip
}

output "security_group_id" {
  value = aws_security_group.inference.id
}

output "iam_role_arn" {
  value = aws_iam_role.inference.arn
}
