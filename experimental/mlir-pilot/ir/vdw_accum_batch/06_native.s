	.file	"LLVMDialectModule"
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_tile64_b4_first
.LCPI0_0:
	.long	18                              # 0x12
.LCPI0_4:
	.long	20                              # 0x14
.LCPI0_5:
	.long	21                              # 0x15
.LCPI0_6:
	.long	40                              # 0x28
.LCPI0_7:
	.long	41                              # 0x29
.LCPI0_8:
	.long	60                              # 0x3c
.LCPI0_9:
	.long	61                              # 0x3d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI0_1:
	.quad	0x4018000000000000              # double 6
.LCPI0_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI0_3:
	.quad	0x4008000000000000              # double 3
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI0_10:
	.zero	32
	.text
	.globl	vdw_accum_tile64_b4_first
	.p2align	4
	.type	vdw_accum_tile64_b4_first,@function
vdw_accum_tile64_b4_first:              # @vdw_accum_tile64_b4_first
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r12
	pushq	%rbx
	movl	48(%rsp), %r14d
	xorl	%ebp, %ebp
	movl	$255, %r15d
	movl	$0, %ebx
	vbroadcastsd	152(%rdi), %zmm4
	vbroadcastsd	.LCPI0_2(%rip), %zmm10  # zmm10 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vbroadcastsd	.LCPI0_3(%rip), %zmm11  # zmm11 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vpbroadcastd	.LCPI0_0(%rip), %ymm7   # ymm7 = [18,18,18,18,18,18,18,18]
	vpbroadcastd	.LCPI0_9(%rip), %ymm17  # ymm17 = [61,61,61,61,61,61,61,61]
	movl	$0, %r12d
	movq	96(%rsp), %rax
	movq	88(%rsp), %r10
	movq	80(%rsp), %r11
	vpcmpeqd	%ymm5, %ymm5, %ymm5
	vxorpd	%xmm8, %xmm8, %xmm8
	cmpl	$19, %r14d
	vpbroadcastd	%r14d, %ymm2
	cmovel	%r15d, %ebx
	kmovd	%ebx, %k1
	leal	1(%r14), %ebx
	cmpl	$19, %ebx
	vpbroadcastd	%ebx, %ymm0
	movl	$0, %ebx
	cmovel	%r15d, %ebx
	kmovd	%ebx, %k2
	leal	2(%r14), %ebx
	addl	$3, %r14d
	cmpl	$19, %ebx
	vpbroadcastd	%ebx, %ymm1
	movq	72(%rsp), %rbx
	vpbroadcastd	%r14d, %ymm3
	cmovel	%r15d, %r12d
	cmpl	$19, %r14d
	movq	64(%rsp), %r14
	cmovel	%r15d, %ebp
	movq	56(%rsp), %r15
	kmovd	%r12d, %k3
	movq	$-8, %r12
	kmovd	%ebp, %k4
	.p2align	4
.LBB0_1:                                # =>This Inner Loop Header: Depth=1
	vpaddd	32(%r9,%r12,4), %ymm5, %ymm6
	vmovupd	64(%rdx,%r12,8), %zmm19
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm12, %xmm12, %xmm12
	kxnorw	%k0, %k0, %k7
	vpmaxsd	.LCPI0_10(%rip), %ymm6, %ymm9
	vpcmpgtd	%ymm6, %ymm7, %k6
	vpxor	%xmm6, %xmm6, %xmm6
	vpminsd	%ymm7, %ymm9, %ymm18
	vpsubd	%ymm5, %ymm18, %ymm9
	vgatherdpd	(%rdi,%ymm9,8), %zmm12 {%k5}
	vcmpunordpd	%zmm8, %zmm19, %k5
	vcmplepd	%zmm19, %zmm12, %k6 {%k6}
	vmovdqa32	%ymm9, %ymm18 {%k6}
	vmovdqa32	%ymm7, %ymm18 {%k5}
	vpsubd	%ymm5, %ymm18, %ymm27
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm9, %xmm9, %xmm9
	vpmovzxdq	%ymm27, %zmm21          # zmm21 = ymm27[0],zero,ymm27[1],zero,ymm27[2],zero,ymm27[3],zero,ymm27[4],zero,ymm27[5],zero,ymm27[6],zero,ymm27[7],zero
	vgatherdpd	(%rdi,%ymm18,8), %zmm6 {%k5}
	kxnorw	%k0, %k0, %k5
	vpcmpeqd	%ymm2, %ymm27, %k6
	vgatherqpd	(%rdi,%zmm21,8), %zmm9 {%k5}
	vpcmpeqd	%ymm2, %ymm18, %k5
	vmovapd	%zmm10, %zmm31 {%k5} {z}
	vpcmpeqd	%ymm0, %ymm18, %k5
	vsubpd	%zmm6, %zmm9, %zmm22
	vsubpd	%zmm19, %zmm9, %zmm9
	vsubpd	%zmm6, %zmm19, %zmm6
	vdivpd	.LCPI0_1(%rip){1to8}, %zmm22, %zmm23
	vdivpd	%zmm22, %zmm9, %zmm29
	vdivpd	%zmm22, %zmm6, %zmm28
	vmovapd	%zmm10, %zmm6 {%k6} {z}
	vpcmpeqd	%ymm0, %ymm27, %k6
	vmovapd	%zmm10, %zmm9 {%k5} {z}
	vpcmpeqd	%ymm1, %ymm18, %k5
	vmovapd	%zmm10, %zmm12 {%k6} {z}
	vpcmpeqd	%ymm1, %ymm27, %k6
	vmovapd	%zmm10, %zmm13 {%k5} {z}
	vpcmpeqd	%ymm3, %ymm18, %k5
	vmovapd	%zmm10, %zmm14 {%k6} {z}
	vpcmpeqd	%ymm3, %ymm27, %k6
	vmovapd	%zmm10, %zmm15 {%k5} {z}
	vcmpneqpd	%zmm4, %zmm19, %k5
	vxorpd	%xmm19, %xmm19, %xmm19
	vgatherqpd	(%rsi,%zmm21,8), %zmm19 {%k7}
	vxorpd	%xmm21, %xmm21, %xmm21
	vmovapd	%zmm10, %zmm16 {%k6} {z}
	kxnorw	%k0, %k0, %k6
	vgatherdpd	(%rsi,%ymm18,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm6, %zmm28, %zmm20
	vmulpd	%zmm12, %zmm28, %zmm24
	vmulpd	%zmm14, %zmm28, %zmm30
	vmulpd	%zmm16, %zmm28, %zmm27
	vmulpd	%zmm28, %zmm28, %zmm26
	vmulpd	%zmm29, %zmm29, %zmm25
	vfmsub231pd	%zmm28, %zmm26, %zmm28  # zmm28 = (zmm26 * zmm28) - zmm28
	vfmadd231pd	%zmm9, %zmm29, %zmm24   # zmm24 = (zmm29 * zmm9) + zmm24
	vfmadd231pd	%zmm31, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm31) + zmm20
	vfmadd231pd	%zmm13, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm13) + zmm30
	vfmadd231pd	%zmm15, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm15) + zmm27
	vfmsub231pd	%zmm29, %zmm25, %zmm29  # zmm29 = (zmm25 * zmm29) - zmm29
	vfmsub213pd	%zmm10, %zmm11, %zmm25  # zmm25 = (zmm11 * zmm25) - zmm10
	vfmsub213pd	%zmm10, %zmm11, %zmm26  # zmm26 = (zmm11 * zmm26) - zmm10
	vsubpd	%zmm9, %zmm12, %zmm9
	vmulpd	%zmm29, %zmm22, %zmm29
	vmulpd	%zmm28, %zmm22, %zmm28
	vdivpd	%zmm22, %zmm10, %zmm22
	vmulpd	%zmm25, %zmm23, %zmm25
	vmulpd	%zmm29, %zmm23, %zmm29
	vmulpd	%zmm28, %zmm23, %zmm28
	vmulpd	%zmm26, %zmm23, %zmm23
	vsubpd	%zmm31, %zmm6, %zmm26
	vmulpd	%zmm25, %zmm21, %zmm6
	vpaddd	.LCPI0_6(%rip){1to8}, %ymm18, %ymm31
	vfmadd231pd	%zmm21, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm21) + zmm20
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmadd231pd	%zmm19, %zmm28, %zmm20  # zmm20 = (zmm28 * zmm19) + zmm20
	vfmsub231pd	%zmm26, %zmm22, %zmm6   # zmm6 = (zmm22 * zmm26) - zmm6
	vpaddd	.LCPI0_4(%rip){1to8}, %ymm18, %ymm26
	vfmadd231pd	%zmm19, %zmm23, %zmm6   # zmm6 = (zmm23 * zmm19) + zmm6
	vpmovzxdq	%ymm26, %zmm19          # zmm19 = ymm26[0],zero,ymm26[1],zero,ymm26[2],zero,ymm26[3],zero,ymm26[4],zero,ymm26[5],zero,ymm26[6],zero,ymm26[7],zero
	vpaddd	.LCPI0_8(%rip){1to8}, %ymm18, %ymm26
	vgatherqpd	(%rsi,%zmm19,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm19, %xmm19, %xmm19
	vmulpd	%zmm21, %zmm25, %zmm12
	vfmadd231pd	%zmm21, %zmm29, %zmm24  # zmm24 = (zmm29 * zmm21) + zmm24
	vfmsub231pd	%zmm9, %zmm22, %zmm12   # zmm12 = (zmm22 * zmm9) - zmm12
	vpmovzxdq	%ymm31, %zmm9           # zmm9 = ymm31[0],zero,ymm31[1],zero,ymm31[2],zero,ymm31[3],zero,ymm31[4],zero,ymm31[5],zero,ymm31[6],zero,ymm31[7],zero
	vgatherqpd	(%rsi,%zmm9,8), %zmm19 {%k6}
	vsubpd	%zmm13, %zmm14, %zmm9
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm14, %xmm14, %xmm14
	vmulpd	%zmm19, %zmm25, %zmm13
	vfmadd231pd	%zmm19, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm19) + zmm30
	vmovupd	64(%r14,%r12,8), %zmm19
	vfmsub231pd	%zmm9, %zmm22, %zmm13   # zmm13 = (zmm22 * zmm9) - zmm13
	vpmovzxdq	%ymm26, %zmm9           # zmm9 = ymm26[0],zero,ymm26[1],zero,ymm26[2],zero,ymm26[3],zero,ymm26[4],zero,ymm26[5],zero,ymm26[6],zero,ymm26[7],zero
	vgatherqpd	(%rsi,%zmm9,8), %zmm14 {%k6}
	vsubpd	%zmm15, %zmm16, %zmm9
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm16, %xmm16, %xmm16
	vmovapd	%zmm19, %zmm21 {%k2} {z}
	vmulpd	%zmm14, %zmm25, %zmm15
	vfmadd231pd	%zmm14, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm14) + zmm27
	vxorpd	%xmm14, %xmm14, %xmm14
	vfmsub231pd	%zmm9, %zmm22, %zmm15   # zmm15 = (zmm22 * zmm9) - zmm15
	vpaddd	.LCPI0_5(%rip){1to8}, %ymm18, %ymm22
	vpmovzxdq	%ymm22, %zmm9           # zmm9 = ymm22[0],zero,ymm22[1],zero,ymm22[2],zero,ymm22[3],zero,ymm22[4],zero,ymm22[5],zero,ymm22[6],zero,ymm22[7],zero
	vmovupd	64(%r15,%r12,8), %zmm22
	vgatherqpd	(%rsi,%zmm9,8), %zmm16 {%k6}
	kxnorw	%k0, %k0, %k6
	vpcmpneqd	%ymm7, %ymm18, %k0
	vfmadd231pd	%zmm16, %zmm23, %zmm12  # zmm12 = (zmm23 * zmm16) + zmm12
	vfmadd231pd	%zmm16, %zmm28, %zmm24  # zmm24 = (zmm28 * zmm16) + zmm24
	vpaddd	.LCPI0_7(%rip){1to8}, %ymm18, %ymm16
	vpmovzxdq	%ymm16, %zmm9           # zmm9 = ymm16[0],zero,ymm16[1],zero,ymm16[2],zero,ymm16[3],zero,ymm16[4],zero,ymm16[5],zero,ymm16[6],zero,ymm16[7],zero
	vmovupd	64(%r8,%r12,8), %zmm16
	vgatherqpd	(%rsi,%zmm9,8), %zmm14 {%k6}
	vpaddd	%ymm17, %ymm18, %ymm9
	kxnorw	%k0, %k0, %k6
	vmovapd	%zmm22, %zmm18 {%k1} {z}
	vpmovzxdq	%ymm9, %zmm9            # zmm9 = ymm9[0],zero,ymm9[1],zero,ymm9[2],zero,ymm9[3],zero,ymm9[4],zero,ymm9[5],zero,ymm9[6],zero,ymm9[7],zero
	vcmpneqpd	%zmm8, %zmm16, %k7
	vfmadd231pd	%zmm14, %zmm23, %zmm13  # zmm13 = (zmm23 * zmm14) + zmm13
	vfmadd231pd	%zmm14, %zmm28, %zmm30  # zmm30 = (zmm28 * zmm14) + zmm30
	vxorpd	%xmm14, %xmm14, %xmm14
	vgatherqpd	(%rsi,%zmm9,8), %zmm14 {%k6}
	vmovupd	64(%rcx,%r12,8), %zmm9
	vfmadd231pd	%zmm23, %zmm14, %zmm15  # zmm15 = (zmm14 * zmm23) + zmm15
	vfmadd231pd	%zmm14, %zmm28, %zmm27  # zmm27 = (zmm28 * zmm14) + zmm27
	vcmpneqpd	%zmm8, %zmm9, %k6
	vfmadd231pd	%zmm6, %zmm9, %zmm20    # zmm20 = (zmm9 * zmm6) + zmm20
	vfmadd231pd	%zmm12, %zmm9, %zmm24   # zmm24 = (zmm9 * zmm12) + zmm24
	vmulpd	%zmm12, %zmm19, %zmm12
	vmulpd	%zmm6, %zmm22, %zmm6
	vfmadd231pd	%zmm13, %zmm9, %zmm30   # zmm30 = (zmm9 * zmm13) + zmm30
	vfmadd231pd	%zmm9, %zmm15, %zmm27   # zmm27 = (zmm15 * zmm9) + zmm27
	korb	%k7, %k6, %k6
	korb	%k6, %k5, %k6
	vmulpd	%zmm12, %zmm16, %zmm12
	korb	%k0, %k6, %k6
	vmulpd	%zmm20, %zmm22, %zmm18 {%k6}
	vmovupd	64(%rbx,%r12,8), %zmm20
	vmulpd	%zmm24, %zmm19, %zmm21 {%k6}
	vmovupd	64(%r11,%r12,8), %zmm19
	vfmadd231pd	%zmm6, %zmm16, %zmm12   # zmm12 = (zmm16 * zmm6) + zmm12
	vaddpd	%zmm21, %zmm18, %zmm14
	vmulpd	%zmm13, %zmm20, %zmm13
	vmovapd	%zmm20, %zmm6 {%k3} {z}
	vmulpd	%zmm30, %zmm20, %zmm6 {%k6}
	vmovapd	%zmm19, %zmm9 {%k4} {z}
	vmulpd	%zmm27, %zmm19, %zmm9 {%k6}
	vfmadd213pd	%zmm12, %zmm16, %zmm13  # zmm13 = (zmm16 * zmm13) + zmm12
	vmulpd	%zmm15, %zmm19, %zmm12
	vaddpd	%zmm6, %zmm14, %zmm6
	vaddpd	%zmm9, %zmm6, %zmm6
	vfmadd213pd	%zmm13, %zmm16, %zmm12 {%k5} {z} # zmm12 {%k5} {z} = (zmm16 * zmm12) + zmm13
	vmovupd	%zmm6, 64(%r10,%r12,8)
	vmovupd	%zmm12, 64(%rax,%r12,8)
	addq	$8, %r12
	cmpq	$56, %r12
	jb	.LBB0_1
# %bb.2:
	popq	%rbx
	popq	%r12
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end0:
	.size	vdw_accum_tile64_b4_first, .Lfunc_end0-vdw_accum_tile64_b4_first
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_tile64_b4_add
.LCPI1_0:
	.long	18                              # 0x12
.LCPI1_4:
	.long	20                              # 0x14
.LCPI1_5:
	.long	21                              # 0x15
.LCPI1_6:
	.long	40                              # 0x28
.LCPI1_7:
	.long	41                              # 0x29
.LCPI1_8:
	.long	60                              # 0x3c
.LCPI1_9:
	.long	61                              # 0x3d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI1_1:
	.quad	0x4018000000000000              # double 6
.LCPI1_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI1_3:
	.quad	0x4008000000000000              # double 3
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI1_10:
	.zero	32
	.text
	.globl	vdw_accum_tile64_b4_add
	.p2align	4
	.type	vdw_accum_tile64_b4_add,@function
vdw_accum_tile64_b4_add:                # @vdw_accum_tile64_b4_add
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r12
	pushq	%rbx
	movl	48(%rsp), %r14d
	xorl	%ebp, %ebp
	movl	$255, %r15d
	movl	$0, %ebx
	vbroadcastsd	152(%rdi), %zmm4
	vbroadcastsd	.LCPI1_2(%rip), %zmm10  # zmm10 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vbroadcastsd	.LCPI1_3(%rip), %zmm11  # zmm11 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vpbroadcastd	.LCPI1_0(%rip), %ymm7   # ymm7 = [18,18,18,18,18,18,18,18]
	vpbroadcastd	.LCPI1_9(%rip), %ymm17  # ymm17 = [61,61,61,61,61,61,61,61]
	movl	$0, %r12d
	movq	96(%rsp), %rax
	movq	88(%rsp), %r10
	movq	80(%rsp), %r11
	vpcmpeqd	%ymm5, %ymm5, %ymm5
	vxorpd	%xmm8, %xmm8, %xmm8
	cmpl	$19, %r14d
	vpbroadcastd	%r14d, %ymm2
	cmovel	%r15d, %ebx
	kmovd	%ebx, %k1
	leal	1(%r14), %ebx
	cmpl	$19, %ebx
	vpbroadcastd	%ebx, %ymm0
	movl	$0, %ebx
	cmovel	%r15d, %ebx
	kmovd	%ebx, %k2
	leal	2(%r14), %ebx
	addl	$3, %r14d
	cmpl	$19, %ebx
	vpbroadcastd	%ebx, %ymm1
	movq	72(%rsp), %rbx
	vpbroadcastd	%r14d, %ymm3
	cmovel	%r15d, %r12d
	cmpl	$19, %r14d
	movq	64(%rsp), %r14
	cmovel	%r15d, %ebp
	movq	56(%rsp), %r15
	kmovd	%r12d, %k3
	movq	$-8, %r12
	kmovd	%ebp, %k4
	.p2align	4
.LBB1_1:                                # =>This Inner Loop Header: Depth=1
	vpaddd	32(%r9,%r12,4), %ymm5, %ymm6
	vmovupd	64(%rdx,%r12,8), %zmm19
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm12, %xmm12, %xmm12
	kxnorw	%k0, %k0, %k7
	vpmaxsd	.LCPI1_10(%rip), %ymm6, %ymm9
	vpcmpgtd	%ymm6, %ymm7, %k6
	vpxor	%xmm6, %xmm6, %xmm6
	vpminsd	%ymm7, %ymm9, %ymm18
	vpsubd	%ymm5, %ymm18, %ymm9
	vgatherdpd	(%rdi,%ymm9,8), %zmm12 {%k5}
	vcmpunordpd	%zmm8, %zmm19, %k5
	vcmplepd	%zmm19, %zmm12, %k6 {%k6}
	vmovdqa32	%ymm9, %ymm18 {%k6}
	vmovdqa32	%ymm7, %ymm18 {%k5}
	vpsubd	%ymm5, %ymm18, %ymm27
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm9, %xmm9, %xmm9
	vpmovzxdq	%ymm27, %zmm21          # zmm21 = ymm27[0],zero,ymm27[1],zero,ymm27[2],zero,ymm27[3],zero,ymm27[4],zero,ymm27[5],zero,ymm27[6],zero,ymm27[7],zero
	vgatherdpd	(%rdi,%ymm18,8), %zmm6 {%k5}
	kxnorw	%k0, %k0, %k5
	vpcmpeqd	%ymm2, %ymm27, %k6
	vgatherqpd	(%rdi,%zmm21,8), %zmm9 {%k5}
	vpcmpeqd	%ymm2, %ymm18, %k5
	vmovapd	%zmm10, %zmm31 {%k5} {z}
	vpcmpeqd	%ymm0, %ymm18, %k5
	vsubpd	%zmm6, %zmm9, %zmm22
	vsubpd	%zmm19, %zmm9, %zmm9
	vsubpd	%zmm6, %zmm19, %zmm6
	vdivpd	.LCPI1_1(%rip){1to8}, %zmm22, %zmm23
	vdivpd	%zmm22, %zmm9, %zmm29
	vdivpd	%zmm22, %zmm6, %zmm28
	vmovapd	%zmm10, %zmm6 {%k6} {z}
	vpcmpeqd	%ymm0, %ymm27, %k6
	vmovapd	%zmm10, %zmm9 {%k5} {z}
	vpcmpeqd	%ymm1, %ymm18, %k5
	vmovapd	%zmm10, %zmm12 {%k6} {z}
	vpcmpeqd	%ymm1, %ymm27, %k6
	vmovapd	%zmm10, %zmm13 {%k5} {z}
	vpcmpeqd	%ymm3, %ymm18, %k5
	vmovapd	%zmm10, %zmm14 {%k6} {z}
	vpcmpeqd	%ymm3, %ymm27, %k6
	vmovapd	%zmm10, %zmm15 {%k5} {z}
	vcmpneqpd	%zmm4, %zmm19, %k5
	vxorpd	%xmm19, %xmm19, %xmm19
	vgatherqpd	(%rsi,%zmm21,8), %zmm19 {%k7}
	vxorpd	%xmm21, %xmm21, %xmm21
	vmovapd	%zmm10, %zmm16 {%k6} {z}
	kxnorw	%k0, %k0, %k6
	vgatherdpd	(%rsi,%ymm18,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm6, %zmm28, %zmm20
	vmulpd	%zmm12, %zmm28, %zmm24
	vmulpd	%zmm14, %zmm28, %zmm30
	vmulpd	%zmm16, %zmm28, %zmm27
	vmulpd	%zmm28, %zmm28, %zmm26
	vmulpd	%zmm29, %zmm29, %zmm25
	vfmsub231pd	%zmm28, %zmm26, %zmm28  # zmm28 = (zmm26 * zmm28) - zmm28
	vfmadd231pd	%zmm9, %zmm29, %zmm24   # zmm24 = (zmm29 * zmm9) + zmm24
	vfmadd231pd	%zmm31, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm31) + zmm20
	vfmadd231pd	%zmm13, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm13) + zmm30
	vfmadd231pd	%zmm15, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm15) + zmm27
	vfmsub231pd	%zmm29, %zmm25, %zmm29  # zmm29 = (zmm25 * zmm29) - zmm29
	vfmsub213pd	%zmm10, %zmm11, %zmm25  # zmm25 = (zmm11 * zmm25) - zmm10
	vfmsub213pd	%zmm10, %zmm11, %zmm26  # zmm26 = (zmm11 * zmm26) - zmm10
	vsubpd	%zmm9, %zmm12, %zmm9
	vpaddd	.LCPI1_6(%rip){1to8}, %ymm18, %ymm12
	vmulpd	%zmm29, %zmm22, %zmm29
	vmulpd	%zmm28, %zmm22, %zmm28
	vdivpd	%zmm22, %zmm10, %zmm22
	vmulpd	%zmm25, %zmm23, %zmm25
	vmulpd	%zmm29, %zmm23, %zmm29
	vmulpd	%zmm28, %zmm23, %zmm28
	vmulpd	%zmm26, %zmm23, %zmm23
	vsubpd	%zmm31, %zmm6, %zmm26
	vpaddd	.LCPI1_4(%rip){1to8}, %ymm18, %ymm31
	vmulpd	%zmm21, %zmm25, %zmm6
	vfmadd231pd	%zmm21, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm21) + zmm20
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmadd231pd	%zmm19, %zmm28, %zmm20  # zmm20 = (zmm28 * zmm19) + zmm20
	vfmsub231pd	%zmm26, %zmm22, %zmm6   # zmm6 = (zmm22 * zmm26) - zmm6
	vxorpd	%xmm26, %xmm26, %xmm26
	vfmadd231pd	%zmm19, %zmm23, %zmm6   # zmm6 = (zmm23 * zmm19) + zmm6
	vpmovzxdq	%ymm31, %zmm19          # zmm19 = ymm31[0],zero,ymm31[1],zero,ymm31[2],zero,ymm31[3],zero,ymm31[4],zero,ymm31[5],zero,ymm31[6],zero,ymm31[7],zero
	vgatherqpd	(%rsi,%zmm19,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm21, %zmm25, %zmm19
	vfmadd231pd	%zmm21, %zmm29, %zmm24  # zmm24 = (zmm29 * zmm21) + zmm24
	vmovupd	64(%r15,%r12,8), %zmm21
	vfmsub231pd	%zmm9, %zmm22, %zmm19   # zmm19 = (zmm22 * zmm9) - zmm19
	vpmovzxdq	%ymm12, %zmm9           # zmm9 = ymm12[0],zero,ymm12[1],zero,ymm12[2],zero,ymm12[3],zero,ymm12[4],zero,ymm12[5],zero,ymm12[6],zero,ymm12[7],zero
	vgatherqpd	(%rsi,%zmm9,8), %zmm26 {%k6}
	vsubpd	%zmm13, %zmm14, %zmm9
	vpaddd	.LCPI1_8(%rip){1to8}, %ymm18, %ymm14
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm13, %xmm13, %xmm13
	vmulpd	%zmm26, %zmm25, %zmm12
	vfmadd231pd	%zmm26, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm26) + zmm30
	vfmsub231pd	%zmm9, %zmm22, %zmm12   # zmm12 = (zmm22 * zmm9) - zmm12
	vpmovzxdq	%ymm14, %zmm9           # zmm9 = ymm14[0],zero,ymm14[1],zero,ymm14[2],zero,ymm14[3],zero,ymm14[4],zero,ymm14[5],zero,ymm14[6],zero,ymm14[7],zero
	vsubpd	%zmm15, %zmm16, %zmm14
	vxorpd	%xmm15, %xmm15, %xmm15
	vmovapd	%zmm21, %zmm16 {%k1} {z}
	vgatherqpd	(%rsi,%zmm9,8), %zmm13 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm13, %zmm25, %zmm9
	vfmadd231pd	%zmm13, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm13) + zmm27
	vpaddd	.LCPI1_7(%rip){1to8}, %ymm18, %ymm13
	vfmsub231pd	%zmm14, %zmm22, %zmm9   # zmm9 = (zmm22 * zmm14) - zmm9
	vpaddd	.LCPI1_5(%rip){1to8}, %ymm18, %ymm14
	vpmovzxdq	%ymm13, %zmm13          # zmm13 = ymm13[0],zero,ymm13[1],zero,ymm13[2],zero,ymm13[3],zero,ymm13[4],zero,ymm13[5],zero,ymm13[6],zero,ymm13[7],zero
	vpmovzxdq	%ymm14, %zmm14          # zmm14 = ymm14[0],zero,ymm14[1],zero,ymm14[2],zero,ymm14[3],zero,ymm14[4],zero,ymm14[5],zero,ymm14[6],zero,ymm14[7],zero
	vgatherqpd	(%rsi,%zmm14,8), %zmm15 {%k6}
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm14, %xmm14, %xmm14
	vpcmpneqd	%ymm7, %ymm18, %k0
	vgatherqpd	(%rsi,%zmm13,8), %zmm14 {%k6}
	vpaddd	%ymm17, %ymm18, %ymm13
	kxnorw	%k0, %k0, %k6
	vmovupd	64(%r14,%r12,8), %zmm18
	vpmovzxdq	%ymm13, %zmm13          # zmm13 = ymm13[0],zero,ymm13[1],zero,ymm13[2],zero,ymm13[3],zero,ymm13[4],zero,ymm13[5],zero,ymm13[6],zero,ymm13[7],zero
	vfmadd231pd	%zmm15, %zmm23, %zmm19  # zmm19 = (zmm23 * zmm15) + zmm19
	vfmadd231pd	%zmm15, %zmm28, %zmm24  # zmm24 = (zmm28 * zmm15) + zmm24
	vmovupd	64(%r8,%r12,8), %zmm15
	vfmadd231pd	%zmm14, %zmm23, %zmm12  # zmm12 = (zmm23 * zmm14) + zmm12
	vfmadd231pd	%zmm14, %zmm28, %zmm30  # zmm30 = (zmm28 * zmm14) + zmm30
	vxorpd	%xmm14, %xmm14, %xmm14
	vgatherqpd	(%rsi,%zmm13,8), %zmm14 {%k6}
	vmovupd	64(%rcx,%r12,8), %zmm13
	vfmadd231pd	%zmm23, %zmm14, %zmm9   # zmm9 = (zmm14 * zmm23) + zmm9
	vfmadd231pd	%zmm14, %zmm28, %zmm27  # zmm27 = (zmm28 * zmm14) + zmm27
	vmovapd	%zmm18, %zmm14 {%k2} {z}
	vcmpneqpd	%zmm8, %zmm15, %k7
	vcmpneqpd	%zmm8, %zmm13, %k6
	vfmadd231pd	%zmm6, %zmm13, %zmm20   # zmm20 = (zmm13 * zmm6) + zmm20
	vmulpd	%zmm6, %zmm21, %zmm6
	vfmadd231pd	%zmm19, %zmm13, %zmm24  # zmm24 = (zmm13 * zmm19) + zmm24
	vfmadd231pd	%zmm12, %zmm13, %zmm30  # zmm30 = (zmm13 * zmm12) + zmm30
	vfmadd231pd	%zmm13, %zmm9, %zmm27   # zmm27 = (zmm9 * zmm13) + zmm27
	korb	%k7, %k6, %k6
	korb	%k6, %k5, %k6
	vmulpd	%zmm6, %zmm15, %zmm6 {%k5} {z}
	vaddpd	64(%rax,%r12,8), %zmm6, %zmm6
	korb	%k0, %k6, %k6
	vmulpd	%zmm20, %zmm21, %zmm16 {%k6}
	vaddpd	64(%r10,%r12,8), %zmm16, %zmm16
	vmulpd	%zmm24, %zmm18, %zmm14 {%k6}
	vmulpd	%zmm19, %zmm18, %zmm18
	vmovupd	64(%rbx,%r12,8), %zmm19
	vmulpd	%zmm12, %zmm19, %zmm12
	vaddpd	%zmm14, %zmm16, %zmm14
	vmulpd	%zmm18, %zmm15, %zmm16 {%k5} {z}
	vmulpd	%zmm12, %zmm15, %zmm12 {%k5} {z}
	vaddpd	%zmm16, %zmm6, %zmm6
	vmovapd	%zmm19, %zmm16 {%k3} {z}
	vmulpd	%zmm30, %zmm19, %zmm16 {%k6}
	vaddpd	%zmm16, %zmm14, %zmm14
	vmovupd	64(%r11,%r12,8), %zmm16
	vaddpd	%zmm12, %zmm6, %zmm6
	vmulpd	%zmm9, %zmm16, %zmm9
	vmovapd	%zmm16, %zmm13 {%k4} {z}
	vmulpd	%zmm27, %zmm16, %zmm13 {%k6}
	vmulpd	%zmm9, %zmm15, %zmm9 {%k5} {z}
	vaddpd	%zmm13, %zmm14, %zmm13
	vaddpd	%zmm9, %zmm6, %zmm6
	vmovupd	%zmm13, 64(%r10,%r12,8)
	vmovupd	%zmm6, 64(%rax,%r12,8)
	addq	$8, %r12
	cmpq	$56, %r12
	jb	.LBB1_1
# %bb.2:
	popq	%rbx
	popq	%r12
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end1:
	.size	vdw_accum_tile64_b4_add, .Lfunc_end1-vdw_accum_tile64_b4_add
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_pot_b4_first_plane
.LCPI2_0:
	.long	18                              # 0x12
.LCPI2_4:
	.long	20                              # 0x14
.LCPI2_5:
	.long	21                              # 0x15
.LCPI2_6:
	.long	40                              # 0x28
.LCPI2_7:
	.long	41                              # 0x29
.LCPI2_8:
	.long	60                              # 0x3c
.LCPI2_9:
	.long	61                              # 0x3d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI2_1:
	.quad	0x4018000000000000              # double 6
.LCPI2_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI2_3:
	.quad	0x4008000000000000              # double 3
	.text
	.globl	vdw_accum_pot_b4_first_plane
	.p2align	4
	.type	vdw_accum_pot_b4_first_plane,@function
vdw_accum_pot_b4_first_plane:           # @vdw_accum_pot_b4_first_plane
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movl	64(%rsp), %eax
	xorl	%r10d, %r10d
	movl	$255, %r15d
	movl	$0, %ebp
	movl	$0, %r13d
	movl	$0, %r12d
	movq	%rdi, -80(%rsp)                 # 8-byte Spill
	cmpl	$19, %eax
	leal	1(%rax), %r14d
	leal	2(%rax), %ebx
	leal	3(%rax), %r11d
	cmovel	%r15d, %ebp
	cmpl	$19, %r14d
	cmovel	%r15d, %r13d
	cmpl	$19, %ebx
	cmovel	%r15d, %r12d
	cmpl	$19, %r11d
	cmovel	%r15d, %r10d
	testq	%rdi, %rdi
	jle	.LBB2_5
# %bb.1:                                # %.lr.ph
	movl	64(%rsp), %edi
	movl	%r14d, -96(%rsp)                # 4-byte Spill
	movl	%ebx, -88(%rsp)                 # 4-byte Spill
	movl	%r12d, -92(%rsp)                # 4-byte Spill
	vbroadcastsd	.LCPI2_1(%rip), %zmm16  # zmm16 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vbroadcastsd	.LCPI2_2(%rip), %zmm9   # zmm9 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vpbroadcastd	.LCPI2_0(%rip), %ymm22  # ymm22 = [18,18,18,18,18,18,18,18]
	vpbroadcastd	.LCPI2_4(%rip), %ymm26  # ymm26 = [20,20,20,20,20,20,20,20]
	vpbroadcastd	.LCPI2_5(%rip), %ymm17  # ymm17 = [21,21,21,21,21,21,21,21]
	vpbroadcastd	.LCPI2_6(%rip), %ymm31  # ymm31 = [40,40,40,40,40,40,40,40]
	movl	%r10d, -72(%rsp)                # 4-byte Spill
	movl	%r11d, -84(%rsp)                # 4-byte Spill
	kmovd	%ebp, %k1
	movq	112(%rsp), %rax
	movq	104(%rsp), %r10
	movq	96(%rsp), %r11
	movq	88(%rsp), %rbx
	movq	80(%rsp), %r14
	movq	72(%rsp), %r15
	movq	56(%rsp), %r12
	kmovd	%r13d, %k2
	vpcmpeqd	%ymm4, %ymm4, %ymm4
	xorl	%r13d, %r13d
	vxorpd	%xmm21, %xmm21, %xmm21
	movl	-72(%rsp), %ebp                 # 4-byte Reload
	vpbroadcastd	%edi, %ymm13
	movl	-96(%rsp), %edi                 # 4-byte Reload
	kmovd	%ebp, %k4
	vpbroadcastd	%edi, %ymm1
	movl	-88(%rsp), %edi                 # 4-byte Reload
	vpbroadcastd	%edi, %ymm2
	movl	-92(%rsp), %edi                 # 4-byte Reload
	kmovd	%edi, %k3
	movl	-84(%rsp), %edi                 # 4-byte Reload
	vpbroadcastd	%edi, %ymm6
	.p2align	4
.LBB2_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB2_3 Depth 2
	vbroadcastsd	152(%rsi), %zmm3
	movq	$-8, %rbp
	vmovups	%zmm3, -72(%rsp)                # 64-byte Spill
	.p2align	4
.LBB2_3:                                #   Parent Loop BB2_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vpaddd	32(%r12,%rbp,4), %ymm4, %ymm5
	vpxor	%xmm8, %xmm8, %xmm8
	vmovupd	64(%rcx,%rbp,8), %zmm19
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm11, %xmm11, %xmm11
	vmovdqa64	%ymm22, %ymm0
	vmovdqa	%ymm2, %ymm3
	vmovdqa64	%ymm26, %ymm10
	vbroadcastsd	.LCPI2_3(%rip), %zmm7   # zmm7 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	kxnorw	%k0, %k0, %k7
	vpmaxsd	%ymm8, %ymm5, %ymm8
	vpcmpgtd	%ymm5, %ymm22, %k6
	vpxor	%xmm5, %xmm5, %xmm5
	vpminsd	%ymm22, %ymm8, %ymm18
	vpsubd	%ymm4, %ymm18, %ymm8
	vgatherdpd	(%rsi,%ymm8,8), %zmm11 {%k5}
	vcmpunordpd	%zmm21, %zmm19, %k5
	vcmplepd	%zmm19, %zmm11, %k6 {%k6}
	vmovdqa32	%ymm8, %ymm18 {%k6}
	vmovdqa32	%ymm22, %ymm18 {%k5}
	vpsubd	%ymm4, %ymm18, %ymm27
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm8, %xmm8, %xmm8
	vmovdqa64	%ymm31, %ymm4
	vpmovzxdq	%ymm27, %zmm21          # zmm21 = ymm27[0],zero,ymm27[1],zero,ymm27[2],zero,ymm27[3],zero,ymm27[4],zero,ymm27[5],zero,ymm27[6],zero,ymm27[7],zero
	vgatherdpd	(%rsi,%ymm18,8), %zmm5 {%k5}
	kxnorw	%k0, %k0, %k5
	vpcmpeqd	%ymm13, %ymm27, %k6
	vgatherqpd	(%rsi,%zmm21,8), %zmm8 {%k5}
	vpcmpeqd	%ymm13, %ymm18, %k5
	vmovapd	%zmm9, %zmm31 {%k5} {z}
	vpcmpeqd	%ymm1, %ymm18, %k5
	vsubpd	%zmm5, %zmm8, %zmm22
	vsubpd	%zmm19, %zmm8, %zmm8
	vsubpd	%zmm5, %zmm19, %zmm5
	vdivpd	%zmm22, %zmm8, %zmm29
	vdivpd	%zmm22, %zmm5, %zmm28
	vmovapd	%zmm9, %zmm5 {%k6} {z}
	vpcmpeqd	%ymm1, %ymm27, %k6
	vmovapd	%zmm9, %zmm8 {%k5} {z}
	vpcmpeqd	%ymm2, %ymm18, %k5
	vdivpd	%zmm16, %zmm22, %zmm23
	vmovapd	%zmm9, %zmm11 {%k6} {z}
	vpcmpeqd	%ymm2, %ymm27, %k6
	vmovdqa	%ymm1, %ymm2
	vmovdqa	%ymm13, %ymm1
	vmovapd	%zmm9, %zmm12 {%k5} {z}
	vpcmpeqd	%ymm6, %ymm18, %k5
	vmovapd	%zmm9, %zmm13 {%k6} {z}
	vpcmpeqd	%ymm6, %ymm27, %k6
	vmovapd	%zmm9, %zmm14 {%k5} {z}
	vcmpneqpd	-72(%rsp), %zmm19, %k5  # 64-byte Folded Reload
	vxorpd	%xmm19, %xmm19, %xmm19
	vgatherqpd	(%rdx,%zmm21,8), %zmm19 {%k7}
	vxorpd	%xmm21, %xmm21, %xmm21
	vmovapd	%zmm9, %zmm15 {%k6} {z}
	kxnorw	%k0, %k0, %k6
	vgatherdpd	(%rdx,%ymm18,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm5, %zmm28, %zmm20
	vmulpd	%zmm11, %zmm28, %zmm24
	vmulpd	%zmm13, %zmm28, %zmm30
	vmulpd	%zmm15, %zmm28, %zmm27
	vmulpd	%zmm28, %zmm28, %zmm26
	vmulpd	%zmm29, %zmm29, %zmm25
	vfmsub231pd	%zmm28, %zmm26, %zmm28  # zmm28 = (zmm26 * zmm28) - zmm28
	vfmadd231pd	%zmm8, %zmm29, %zmm24   # zmm24 = (zmm29 * zmm8) + zmm24
	vfmadd231pd	%zmm31, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm31) + zmm20
	vfmadd231pd	%zmm12, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm12) + zmm30
	vfmadd231pd	%zmm14, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm14) + zmm27
	vfmsub231pd	%zmm29, %zmm25, %zmm29  # zmm29 = (zmm25 * zmm29) - zmm29
	vfmsub213pd	%zmm9, %zmm7, %zmm25    # zmm25 = (zmm7 * zmm25) - zmm9
	vfmsub213pd	%zmm9, %zmm7, %zmm26    # zmm26 = (zmm7 * zmm26) - zmm9
	vpaddd	%ymm10, %ymm18, %ymm7
	vsubpd	%zmm8, %zmm11, %zmm8
	vmulpd	%zmm29, %zmm22, %zmm29
	vmulpd	%zmm28, %zmm22, %zmm28
	vdivpd	%zmm22, %zmm9, %zmm22
	vmulpd	%zmm25, %zmm23, %zmm25
	vmulpd	%zmm29, %zmm23, %zmm29
	vmulpd	%zmm28, %zmm23, %zmm28
	vmulpd	%zmm26, %zmm23, %zmm23
	vsubpd	%zmm31, %zmm5, %zmm26
	vmulpd	%zmm25, %zmm21, %zmm5
	vmovdqa64	%ymm4, %ymm31
	vpcmpeqd	%ymm4, %ymm4, %ymm4
	vfmadd231pd	%zmm21, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm21) + zmm20
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmadd231pd	%zmm19, %zmm28, %zmm20  # zmm20 = (zmm28 * zmm19) + zmm20
	vfmsub231pd	%zmm26, %zmm22, %zmm5   # zmm5 = (zmm22 * zmm26) - zmm5
	vmovdqa64	%ymm10, %ymm26
	vpaddd	%ymm31, %ymm18, %ymm10
	vfmadd231pd	%zmm19, %zmm23, %zmm5   # zmm5 = (zmm23 * zmm19) + zmm5
	vpmovzxdq	%ymm7, %zmm19           # zmm19 = ymm7[0],zero,ymm7[1],zero,ymm7[2],zero,ymm7[3],zero,ymm7[4],zero,ymm7[5],zero,ymm7[6],zero,ymm7[7],zero
	vpaddd	.LCPI2_8(%rip){1to8}, %ymm18, %ymm7
	vgatherqpd	(%rdx,%zmm19,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm19, %xmm19, %xmm19
	vmulpd	%zmm21, %zmm25, %zmm11
	vfmadd231pd	%zmm21, %zmm29, %zmm24  # zmm24 = (zmm29 * zmm21) + zmm24
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmsub231pd	%zmm8, %zmm22, %zmm11   # zmm11 = (zmm22 * zmm8) - zmm11
	vpmovzxdq	%ymm10, %zmm8           # zmm8 = ymm10[0],zero,ymm10[1],zero,ymm10[2],zero,ymm10[3],zero,ymm10[4],zero,ymm10[5],zero,ymm10[6],zero,ymm10[7],zero
	vpaddd	%ymm17, %ymm18, %ymm10
	vgatherqpd	(%rdx,%zmm8,8), %zmm19 {%k6}
	vsubpd	%zmm12, %zmm13, %zmm8
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm13, %xmm13, %xmm13
	vmulpd	%zmm19, %zmm25, %zmm12
	vfmadd231pd	%zmm19, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm19) + zmm30
	vmovupd	64(%r14,%rbp,8), %zmm19
	vfmsub231pd	%zmm8, %zmm22, %zmm12   # zmm12 = (zmm22 * zmm8) - zmm12
	vpmovzxdq	%ymm7, %zmm8            # zmm8 = ymm7[0],zero,ymm7[1],zero,ymm7[2],zero,ymm7[3],zero,ymm7[4],zero,ymm7[5],zero,ymm7[6],zero,ymm7[7],zero
	vpbroadcastd	.LCPI2_7(%rip), %ymm7   # ymm7 = [41,41,41,41,41,41,41,41]
	vgatherqpd	(%rdx,%zmm8,8), %zmm13 {%k6}
	vsubpd	%zmm14, %zmm15, %zmm8
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm15, %xmm15, %xmm15
	vpaddd	%ymm7, %ymm18, %ymm7
	vmulpd	%zmm13, %zmm25, %zmm14
	vfmadd231pd	%zmm13, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm13) + zmm27
	vxorpd	%xmm13, %xmm13, %xmm13
	vfmsub231pd	%zmm8, %zmm22, %zmm14   # zmm14 = (zmm22 * zmm8) - zmm14
	vmovdqa64	%ymm0, %ymm22
	vpmovzxdq	%ymm10, %zmm8           # zmm8 = ymm10[0],zero,ymm10[1],zero,ymm10[2],zero,ymm10[3],zero,ymm10[4],zero,ymm10[5],zero,ymm10[6],zero,ymm10[7],zero
	vpbroadcastd	.LCPI2_9(%rip), %ymm0   # ymm0 = [61,61,61,61,61,61,61,61]
	vgatherqpd	(%rdx,%zmm8,8), %zmm15 {%k6}
	vpmovzxdq	%ymm7, %zmm8            # zmm8 = ymm7[0],zero,ymm7[1],zero,ymm7[2],zero,ymm7[3],zero,ymm7[4],zero,ymm7[5],zero,ymm7[6],zero,ymm7[7],zero
	kxnorw	%k0, %k0, %k6
	vpcmpneqd	%ymm22, %ymm18, %k0
	vgatherqpd	(%rdx,%zmm8,8), %zmm13 {%k6}
	vpaddd	%ymm0, %ymm18, %ymm8
	kxnorw	%k0, %k0, %k6
	vmovupd	64(%rbx,%rbp,8), %zmm0
	vpmovzxdq	%ymm8, %zmm8            # zmm8 = ymm8[0],zero,ymm8[1],zero,ymm8[2],zero,ymm8[3],zero,ymm8[4],zero,ymm8[5],zero,ymm8[6],zero,ymm8[7],zero
	vfmadd231pd	%zmm15, %zmm23, %zmm11  # zmm11 = (zmm23 * zmm15) + zmm11
	vfmadd231pd	%zmm15, %zmm28, %zmm24  # zmm24 = (zmm28 * zmm15) + zmm24
	vmovupd	64(%r9,%rbp,8), %zmm15
	vfmadd231pd	%zmm13, %zmm23, %zmm12  # zmm12 = (zmm23 * zmm13) + zmm12
	vfmadd231pd	%zmm13, %zmm28, %zmm30  # zmm30 = (zmm28 * zmm13) + zmm30
	vxorpd	%xmm13, %xmm13, %xmm13
	vgatherqpd	(%rdx,%zmm8,8), %zmm13 {%k6}
	vmovupd	64(%r8,%rbp,8), %zmm8
	vcmpneqpd	%zmm21, %zmm15, %k7
	vfmadd231pd	%zmm23, %zmm13, %zmm14  # zmm14 = (zmm13 * zmm23) + zmm14
	vfmadd231pd	%zmm13, %zmm28, %zmm27  # zmm27 = (zmm28 * zmm13) + zmm27
	vmovupd	64(%r15,%rbp,8), %zmm13
	vfmadd231pd	%zmm11, %zmm8, %zmm24   # zmm24 = (zmm8 * zmm11) + zmm24
	vmulpd	%zmm11, %zmm19, %zmm11
	vcmpneqpd	%zmm21, %zmm8, %k6
	vfmadd231pd	%zmm12, %zmm8, %zmm30   # zmm30 = (zmm8 * zmm12) + zmm30
	vfmadd231pd	%zmm5, %zmm8, %zmm20    # zmm20 = (zmm8 * zmm5) + zmm20
	vmulpd	%zmm12, %zmm0, %zmm12
	vfmadd231pd	%zmm8, %zmm14, %zmm27   # zmm27 = (zmm14 * zmm8) + zmm27
	korb	%k7, %k6, %k6
	vmulpd	%zmm11, %zmm15, %zmm11
	korb	%k6, %k5, %k6
	korb	%k0, %k6, %k6
	vmulpd	%zmm5, %zmm13, %zmm5
	vmovapd	%zmm13, %zmm18 {%k1} {z}
	vmulpd	%zmm20, %zmm13, %zmm18 {%k6}
	vmovapd	%zmm19, %zmm13 {%k2} {z}
	vmulpd	%zmm24, %zmm19, %zmm13 {%k6}
	vfmadd231pd	%zmm5, %zmm15, %zmm11   # zmm11 = (zmm15 * zmm5) + zmm11
	vmovapd	%zmm0, %zmm5 {%k3} {z}
	vmulpd	%zmm30, %zmm0, %zmm5 {%k6}
	vmovupd	64(%r11,%rbp,8), %zmm0
	vfmadd213pd	%zmm11, %zmm15, %zmm12  # zmm12 = (zmm15 * zmm12) + zmm11
	vmovapd	%zmm0, %zmm8 {%k4} {z}
	vmulpd	%zmm14, %zmm0, %zmm11
	vmulpd	%zmm27, %zmm0, %zmm8 {%k6}
	vaddpd	%zmm13, %zmm18, %zmm0
	vmovdqa	%ymm1, %ymm13
	vmovdqa	%ymm2, %ymm1
	vmovdqa	%ymm3, %ymm2
	vaddpd	%zmm5, %zmm0, %zmm5
	vfmadd213pd	%zmm12, %zmm15, %zmm11 {%k5} {z} # zmm11 {%k5} {z} = (zmm15 * zmm11) + zmm12
	vaddpd	%zmm8, %zmm5, %zmm5
	vmovupd	%zmm5, 64(%r10,%rbp,8)
	vmovupd	%zmm11, 64(%rax,%rbp,8)
	addq	$8, %rbp
	cmpq	$56, %rbp
	jb	.LBB2_3
# %bb.4:                                #   in Loop: Header=BB2_2 Depth=1
	addq	$64, %r13
	addq	$512, %rax                      # imm = 0x200
	addq	$512, %r10                      # imm = 0x200
	addq	$512, %r11                      # imm = 0x200
	addq	$512, %rbx                      # imm = 0x200
	addq	$512, %r14                      # imm = 0x200
	addq	$512, %r15                      # imm = 0x200
	addq	$256, %r12                      # imm = 0x100
	addq	$512, %r9                       # imm = 0x200
	addq	$512, %r8                       # imm = 0x200
	addq	$512, %rcx                      # imm = 0x200
	cmpq	-80(%rsp), %r13                 # 8-byte Folded Reload
	jl	.LBB2_2
.LBB2_5:                                # %._crit_edge
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end2:
	.size	vdw_accum_pot_b4_first_plane, .Lfunc_end2-vdw_accum_pot_b4_first_plane
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_pot_b4_add_plane
.LCPI3_0:
	.long	18                              # 0x12
.LCPI3_4:
	.long	20                              # 0x14
.LCPI3_5:
	.long	21                              # 0x15
.LCPI3_6:
	.long	40                              # 0x28
.LCPI3_7:
	.long	41                              # 0x29
.LCPI3_8:
	.long	60                              # 0x3c
.LCPI3_9:
	.long	61                              # 0x3d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI3_1:
	.quad	0x4018000000000000              # double 6
.LCPI3_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI3_3:
	.quad	0x4008000000000000              # double 3
	.text
	.globl	vdw_accum_pot_b4_add_plane
	.p2align	4
	.type	vdw_accum_pot_b4_add_plane,@function
vdw_accum_pot_b4_add_plane:             # @vdw_accum_pot_b4_add_plane
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movl	64(%rsp), %eax
	xorl	%r10d, %r10d
	movl	$255, %r15d
	movl	$0, %ebp
	movl	$0, %r13d
	movl	$0, %r12d
	movq	%rdi, -80(%rsp)                 # 8-byte Spill
	cmpl	$19, %eax
	leal	1(%rax), %r14d
	leal	2(%rax), %ebx
	leal	3(%rax), %r11d
	cmovel	%r15d, %ebp
	cmpl	$19, %r14d
	cmovel	%r15d, %r13d
	cmpl	$19, %ebx
	cmovel	%r15d, %r12d
	cmpl	$19, %r11d
	cmovel	%r15d, %r10d
	testq	%rdi, %rdi
	jle	.LBB3_5
# %bb.1:                                # %.lr.ph
	movl	64(%rsp), %edi
	movl	%r14d, -96(%rsp)                # 4-byte Spill
	movl	%ebx, -88(%rsp)                 # 4-byte Spill
	movl	%r12d, -92(%rsp)                # 4-byte Spill
	vbroadcastsd	.LCPI3_1(%rip), %zmm9   # zmm9 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vbroadcastsd	.LCPI3_2(%rip), %zmm16  # zmm16 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vpbroadcastd	.LCPI3_0(%rip), %ymm6   # ymm6 = [18,18,18,18,18,18,18,18]
	vpbroadcastd	.LCPI3_4(%rip), %ymm31  # ymm31 = [20,20,20,20,20,20,20,20]
	vpbroadcastd	.LCPI3_5(%rip), %ymm17  # ymm17 = [21,21,21,21,21,21,21,21]
	vpbroadcastd	.LCPI3_7(%rip), %ymm4   # ymm4 = [41,41,41,41,41,41,41,41]
	vpbroadcastd	.LCPI3_9(%rip), %ymm7   # ymm7 = [61,61,61,61,61,61,61,61]
	movl	%r10d, -72(%rsp)                # 4-byte Spill
	movl	%r11d, -84(%rsp)                # 4-byte Spill
	kmovd	%ebp, %k1
	movq	112(%rsp), %rax
	movq	104(%rsp), %r10
	movq	96(%rsp), %r11
	movq	88(%rsp), %rbx
	movq	80(%rsp), %r14
	movq	72(%rsp), %r15
	movq	56(%rsp), %r12
	kmovd	%r13d, %k2
	vpcmpeqd	%ymm13, %ymm13, %ymm13
	xorl	%r13d, %r13d
	vxorpd	%xmm21, %xmm21, %xmm21
	movl	-72(%rsp), %ebp                 # 4-byte Reload
	vpbroadcastd	%edi, %ymm0
	movl	-96(%rsp), %edi                 # 4-byte Reload
	kmovd	%ebp, %k4
	vpbroadcastd	%edi, %ymm1
	movl	-88(%rsp), %edi                 # 4-byte Reload
	vpbroadcastd	%edi, %ymm2
	movl	-92(%rsp), %edi                 # 4-byte Reload
	kmovd	%edi, %k3
	movl	-84(%rsp), %edi                 # 4-byte Reload
	vpbroadcastd	%edi, %ymm3
	.p2align	4
.LBB3_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB3_3 Depth 2
	vbroadcastsd	152(%rsi), %zmm5
	movq	$-8, %rbp
	vmovups	%zmm5, -72(%rsp)                # 64-byte Spill
	.p2align	4
.LBB3_3:                                #   Parent Loop BB3_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vpaddd	32(%r12,%rbp,4), %ymm13, %ymm5
	vpxor	%xmm8, %xmm8, %xmm8
	vmovupd	64(%rcx,%rbp,8), %zmm19
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm11, %xmm11, %xmm11
	vmovdqa64	%ymm31, %ymm10
	kxnorw	%k0, %k0, %k7
	vpmaxsd	%ymm8, %ymm5, %ymm8
	vpcmpgtd	%ymm5, %ymm6, %k6
	vpxor	%xmm5, %xmm5, %xmm5
	vpminsd	%ymm6, %ymm8, %ymm18
	vpsubd	%ymm13, %ymm18, %ymm8
	vgatherdpd	(%rsi,%ymm8,8), %zmm11 {%k5}
	vcmpunordpd	%zmm21, %zmm19, %k5
	vcmplepd	%zmm19, %zmm11, %k6 {%k6}
	vmovdqa32	%ymm8, %ymm18 {%k6}
	vmovdqa32	%ymm6, %ymm18 {%k5}
	vpsubd	%ymm13, %ymm18, %ymm27
	kxnorw	%k0, %k0, %k5
	vxorpd	%xmm8, %xmm8, %xmm8
	vpmovzxdq	%ymm27, %zmm21          # zmm21 = ymm27[0],zero,ymm27[1],zero,ymm27[2],zero,ymm27[3],zero,ymm27[4],zero,ymm27[5],zero,ymm27[6],zero,ymm27[7],zero
	vgatherdpd	(%rsi,%ymm18,8), %zmm5 {%k5}
	kxnorw	%k0, %k0, %k5
	vpcmpeqd	%ymm0, %ymm27, %k6
	vgatherqpd	(%rsi,%zmm21,8), %zmm8 {%k5}
	vpcmpeqd	%ymm0, %ymm18, %k5
	vmovapd	%zmm16, %zmm31 {%k5} {z}
	vpcmpeqd	%ymm1, %ymm18, %k5
	vsubpd	%zmm5, %zmm8, %zmm22
	vsubpd	%zmm19, %zmm8, %zmm8
	vsubpd	%zmm5, %zmm19, %zmm5
	vdivpd	%zmm22, %zmm8, %zmm29
	vdivpd	%zmm22, %zmm5, %zmm28
	vmovapd	%zmm16, %zmm5 {%k6} {z}
	vpcmpeqd	%ymm1, %ymm27, %k6
	vmovapd	%zmm16, %zmm8 {%k5} {z}
	vpcmpeqd	%ymm2, %ymm18, %k5
	vdivpd	%zmm9, %zmm22, %zmm23
	vmovdqa	%ymm6, %ymm9
	vmovdqa	%ymm3, %ymm6
	vmovapd	%zmm16, %zmm11 {%k6} {z}
	vpcmpeqd	%ymm2, %ymm27, %k6
	vmovapd	%zmm16, %zmm12 {%k5} {z}
	vpcmpeqd	%ymm3, %ymm18, %k5
	vmovapd	%zmm16, %zmm13 {%k6} {z}
	vpcmpeqd	%ymm3, %ymm27, %k6
	vmovdqa	%ymm2, %ymm3
	vmovdqa	%ymm1, %ymm2
	vmovdqa	%ymm0, %ymm1
	vbroadcastsd	.LCPI3_3(%rip), %zmm0   # zmm0 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vmovapd	%zmm16, %zmm14 {%k5} {z}
	vcmpneqpd	-72(%rsp), %zmm19, %k5  # 64-byte Folded Reload
	vxorpd	%xmm19, %xmm19, %xmm19
	vgatherqpd	(%rdx,%zmm21,8), %zmm19 {%k7}
	vxorpd	%xmm21, %xmm21, %xmm21
	vmovapd	%zmm16, %zmm15 {%k6} {z}
	kxnorw	%k0, %k0, %k6
	vgatherdpd	(%rdx,%ymm18,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm5, %zmm28, %zmm20
	vmulpd	%zmm11, %zmm28, %zmm24
	vmulpd	%zmm13, %zmm28, %zmm30
	vmulpd	%zmm15, %zmm28, %zmm27
	vmulpd	%zmm28, %zmm28, %zmm26
	vmulpd	%zmm29, %zmm29, %zmm25
	vfmsub231pd	%zmm28, %zmm26, %zmm28  # zmm28 = (zmm26 * zmm28) - zmm28
	vfmadd231pd	%zmm8, %zmm29, %zmm24   # zmm24 = (zmm29 * zmm8) + zmm24
	vfmadd231pd	%zmm31, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm31) + zmm20
	vfmadd231pd	%zmm12, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm12) + zmm30
	vfmadd231pd	%zmm14, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm14) + zmm27
	vfmsub231pd	%zmm29, %zmm25, %zmm29  # zmm29 = (zmm25 * zmm29) - zmm29
	vfmsub213pd	%zmm16, %zmm0, %zmm25   # zmm25 = (zmm0 * zmm25) - zmm16
	vfmsub213pd	%zmm16, %zmm0, %zmm26   # zmm26 = (zmm0 * zmm26) - zmm16
	vsubpd	%zmm8, %zmm11, %zmm8
	vpaddd	.LCPI3_6(%rip){1to8}, %ymm18, %ymm11
	vmovdqa	%ymm1, %ymm0
	vmovdqa	%ymm2, %ymm1
	vmovdqa	%ymm3, %ymm2
	vmovdqa	%ymm6, %ymm3
	vmovdqa	%ymm9, %ymm6
	vmulpd	%zmm29, %zmm22, %zmm29
	vmulpd	%zmm28, %zmm22, %zmm28
	vdivpd	%zmm22, %zmm16, %zmm22
	vmulpd	%zmm25, %zmm23, %zmm25
	vmulpd	%zmm29, %zmm23, %zmm29
	vmulpd	%zmm28, %zmm23, %zmm28
	vmulpd	%zmm26, %zmm23, %zmm23
	vsubpd	%zmm31, %zmm5, %zmm26
	vmulpd	%zmm21, %zmm25, %zmm5
	vmovdqa64	%ymm10, %ymm31
	vfmadd231pd	%zmm21, %zmm29, %zmm20  # zmm20 = (zmm29 * zmm21) + zmm20
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmadd231pd	%zmm19, %zmm28, %zmm20  # zmm20 = (zmm28 * zmm19) + zmm20
	vfmsub231pd	%zmm26, %zmm22, %zmm5   # zmm5 = (zmm22 * zmm26) - zmm5
	vxorpd	%xmm26, %xmm26, %xmm26
	vfmadd231pd	%zmm19, %zmm23, %zmm5   # zmm5 = (zmm23 * zmm19) + zmm5
	vpaddd	%ymm10, %ymm18, %ymm19
	vpaddd	.LCPI3_8(%rip){1to8}, %ymm18, %ymm10
	vpmovzxdq	%ymm19, %zmm19          # zmm19 = ymm19[0],zero,ymm19[1],zero,ymm19[2],zero,ymm19[3],zero,ymm19[4],zero,ymm19[5],zero,ymm19[6],zero,ymm19[7],zero
	vgatherqpd	(%rdx,%zmm19,8), %zmm21 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm21, %zmm25, %zmm19
	vfmadd231pd	%zmm21, %zmm29, %zmm24  # zmm24 = (zmm29 * zmm21) + zmm24
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmsub231pd	%zmm8, %zmm22, %zmm19   # zmm19 = (zmm22 * zmm8) - zmm19
	vpmovzxdq	%ymm11, %zmm8           # zmm8 = ymm11[0],zero,ymm11[1],zero,ymm11[2],zero,ymm11[3],zero,ymm11[4],zero,ymm11[5],zero,ymm11[6],zero,ymm11[7],zero
	vgatherqpd	(%rdx,%zmm8,8), %zmm26 {%k6}
	vsubpd	%zmm12, %zmm13, %zmm8
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm12, %xmm12, %xmm12
	vsubpd	%zmm14, %zmm15, %zmm13
	vxorpd	%xmm14, %xmm14, %xmm14
	vmulpd	%zmm26, %zmm25, %zmm11
	vfmadd231pd	%zmm26, %zmm29, %zmm30  # zmm30 = (zmm29 * zmm26) + zmm30
	vfmsub231pd	%zmm8, %zmm22, %zmm11   # zmm11 = (zmm22 * zmm8) - zmm11
	vpmovzxdq	%ymm10, %zmm8           # zmm8 = ymm10[0],zero,ymm10[1],zero,ymm10[2],zero,ymm10[3],zero,ymm10[4],zero,ymm10[5],zero,ymm10[6],zero,ymm10[7],zero
	vgatherqpd	(%rdx,%zmm8,8), %zmm12 {%k6}
	kxnorw	%k0, %k0, %k6
	vmulpd	%zmm12, %zmm25, %zmm8
	vfmadd231pd	%zmm12, %zmm29, %zmm27  # zmm27 = (zmm29 * zmm12) + zmm27
	vpaddd	%ymm4, %ymm18, %ymm12
	vpmovzxdq	%ymm12, %zmm12          # zmm12 = ymm12[0],zero,ymm12[1],zero,ymm12[2],zero,ymm12[3],zero,ymm12[4],zero,ymm12[5],zero,ymm12[6],zero,ymm12[7],zero
	vfmsub231pd	%zmm13, %zmm22, %zmm8   # zmm8 = (zmm22 * zmm13) - zmm8
	vpaddd	%ymm17, %ymm18, %ymm13
	vpmovzxdq	%ymm13, %zmm13          # zmm13 = ymm13[0],zero,ymm13[1],zero,ymm13[2],zero,ymm13[3],zero,ymm13[4],zero,ymm13[5],zero,ymm13[6],zero,ymm13[7],zero
	vgatherqpd	(%rdx,%zmm13,8), %zmm14 {%k6}
	kxnorw	%k0, %k0, %k6
	vxorpd	%xmm13, %xmm13, %xmm13
	vpcmpneqd	%ymm9, %ymm18, %k0
	vmovupd	64(%r15,%rbp,8), %zmm9
	vgatherqpd	(%rdx,%zmm12,8), %zmm13 {%k6}
	vpaddd	%ymm7, %ymm18, %ymm12
	kxnorw	%k0, %k0, %k6
	vmovupd	64(%r14,%rbp,8), %zmm18
	vpmovzxdq	%ymm12, %zmm12          # zmm12 = ymm12[0],zero,ymm12[1],zero,ymm12[2],zero,ymm12[3],zero,ymm12[4],zero,ymm12[5],zero,ymm12[6],zero,ymm12[7],zero
	vfmadd231pd	%zmm14, %zmm23, %zmm19  # zmm19 = (zmm23 * zmm14) + zmm19
	vfmadd231pd	%zmm14, %zmm28, %zmm24  # zmm24 = (zmm28 * zmm14) + zmm24
	vmovupd	64(%r9,%rbp,8), %zmm14
	vfmadd231pd	%zmm13, %zmm23, %zmm11  # zmm11 = (zmm23 * zmm13) + zmm11
	vfmadd231pd	%zmm13, %zmm28, %zmm30  # zmm30 = (zmm28 * zmm13) + zmm30
	vxorpd	%xmm13, %xmm13, %xmm13
	vgatherqpd	(%rdx,%zmm12,8), %zmm13 {%k6}
	vmovupd	64(%r8,%rbp,8), %zmm12
	vmovapd	%zmm9, %zmm15 {%k1} {z}
	vmulpd	%zmm19, %zmm18, %zmm10
	vfmadd231pd	%zmm23, %zmm13, %zmm8   # zmm8 = (zmm13 * zmm23) + zmm8
	vfmadd231pd	%zmm13, %zmm28, %zmm27  # zmm27 = (zmm28 * zmm13) + zmm27
	vmovapd	%zmm18, %zmm13 {%k2} {z}
	vcmpneqpd	%zmm21, %zmm14, %k7
	vcmpneqpd	%zmm21, %zmm12, %k6
	vfmadd231pd	%zmm5, %zmm12, %zmm20   # zmm20 = (zmm12 * zmm5) + zmm20
	vmulpd	%zmm5, %zmm9, %zmm5
	vfmadd231pd	%zmm19, %zmm12, %zmm24  # zmm24 = (zmm12 * zmm19) + zmm24
	vfmadd231pd	%zmm11, %zmm12, %zmm30  # zmm30 = (zmm12 * zmm11) + zmm30
	vfmadd231pd	%zmm12, %zmm8, %zmm27   # zmm27 = (zmm8 * zmm12) + zmm27
	korb	%k7, %k6, %k6
	korb	%k6, %k5, %k6
	vmulpd	%zmm5, %zmm14, %zmm5 {%k5} {z}
	vaddpd	64(%rax,%rbp,8), %zmm5, %zmm5
	korb	%k0, %k6, %k6
	vmulpd	%zmm20, %zmm9, %zmm15 {%k6}
	vaddpd	64(%r10,%rbp,8), %zmm15, %zmm15
	vmovupd	64(%rbx,%rbp,8), %zmm9
	vmulpd	%zmm24, %zmm18, %zmm13 {%k6}
	vmulpd	%zmm11, %zmm9, %zmm11
	vaddpd	%zmm13, %zmm15, %zmm13
	vmulpd	%zmm10, %zmm14, %zmm15 {%k5} {z}
	vmulpd	%zmm11, %zmm14, %zmm11 {%k5} {z}
	vaddpd	%zmm15, %zmm5, %zmm5
	vmovapd	%zmm9, %zmm15 {%k3} {z}
	vmulpd	%zmm30, %zmm9, %zmm15 {%k6}
	vmovupd	64(%r11,%rbp,8), %zmm9
	vaddpd	%zmm15, %zmm13, %zmm13
	vaddpd	%zmm11, %zmm5, %zmm5
	vmulpd	%zmm8, %zmm9, %zmm8
	vmovapd	%zmm9, %zmm12 {%k4} {z}
	vmulpd	%zmm27, %zmm9, %zmm12 {%k6}
	vbroadcastsd	.LCPI3_1(%rip), %zmm9   # zmm9 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vmulpd	%zmm8, %zmm14, %zmm8 {%k5} {z}
	vaddpd	%zmm12, %zmm13, %zmm12
	vpcmpeqd	%ymm13, %ymm13, %ymm13
	vaddpd	%zmm8, %zmm5, %zmm5
	vmovupd	%zmm12, 64(%r10,%rbp,8)
	vmovupd	%zmm5, 64(%rax,%rbp,8)
	addq	$8, %rbp
	cmpq	$56, %rbp
	jb	.LBB3_3
# %bb.4:                                #   in Loop: Header=BB3_2 Depth=1
	addq	$64, %r13
	addq	$512, %rax                      # imm = 0x200
	addq	$512, %r10                      # imm = 0x200
	addq	$512, %r11                      # imm = 0x200
	addq	$512, %rbx                      # imm = 0x200
	addq	$512, %r14                      # imm = 0x200
	addq	$512, %r15                      # imm = 0x200
	addq	$256, %r12                      # imm = 0x100
	addq	$512, %r9                       # imm = 0x200
	addq	$512, %r8                       # imm = 0x200
	addq	$512, %rcx                      # imm = 0x200
	cmpq	-80(%rsp), %r13                 # 8-byte Folded Reload
	jl	.LBB3_2
.LBB3_5:                                # %._crit_edge
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end3:
	.size	vdw_accum_pot_b4_add_plane, .Lfunc_end3-vdw_accum_pot_b4_add_plane
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_tile64_b8_first
.LCPI4_0:
	.long	18                              # 0x12
.LCPI4_4:
	.long	20                              # 0x14
.LCPI4_5:
	.long	21                              # 0x15
.LCPI4_6:
	.long	40                              # 0x28
.LCPI4_7:
	.long	41                              # 0x29
.LCPI4_8:
	.long	60                              # 0x3c
.LCPI4_9:
	.long	61                              # 0x3d
.LCPI4_10:
	.long	80                              # 0x50
.LCPI4_11:
	.long	81                              # 0x51
.LCPI4_12:
	.long	100                             # 0x64
.LCPI4_13:
	.long	101                             # 0x65
.LCPI4_14:
	.long	120                             # 0x78
.LCPI4_15:
	.long	121                             # 0x79
.LCPI4_16:
	.long	140                             # 0x8c
.LCPI4_17:
	.long	141                             # 0x8d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI4_1:
	.quad	0x4018000000000000              # double 6
.LCPI4_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI4_3:
	.quad	0x4008000000000000              # double 3
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI4_18:
	.zero	32
	.text
	.globl	vdw_accum_tile64_b8_first
	.p2align	4
	.type	vdw_accum_tile64_b8_first,@function
vdw_accum_tile64_b8_first:              # @vdw_accum_tile64_b8_first
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	subq	$536, %rsp                      # imm = 0x218
	movl	592(%rsp), %eax
	xorl	%r10d, %r10d
	movl	$255, %ebp
	movl	$0, %r15d
	vbroadcastsd	.LCPI4_2(%rip), %zmm10  # zmm10 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	movq	648(%rsp), %rbx
	movq	640(%rsp), %r14
	movq	624(%rsp), %r12
	movq	616(%rsp), %r13
	cmpl	$19, %eax
	vpbroadcastd	%eax, %ymm1
	cmovel	%ebp, %r15d
	vmovdqu	%ymm1, -80(%rsp)                # 32-byte Spill
	vbroadcastsd	152(%rdi), %zmm1
	kmovd	%r15d, %k1
	leal	1(%rax), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -114(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 112(%rsp)                # 32-byte Spill
	kmovd	%r15d, %k1
	leal	2(%rax), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -116(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 80(%rsp)                 # 32-byte Spill
	kmovd	%r15d, %k1
	leal	3(%rax), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -118(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 48(%rsp)                 # 32-byte Spill
	vmovupd	%zmm1, 144(%rsp)                # 64-byte Spill
	kmovd	%r15d, %k1
	leal	4(%rax), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -120(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 16(%rsp)                 # 32-byte Spill
	kmovd	%r15d, %k5
	leal	5(%rax), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, -16(%rsp)                # 32-byte Spill
	kmovd	%r15d, %k6
	leal	6(%rax), %r15d
	addl	$7, %eax
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	vpbroadcastd	%eax, %ymm2
	cmovel	%ebp, %r15d
	cmpl	$19, %eax
	movq	600(%rsp), %rax
	vmovdqu	%ymm0, -48(%rsp)                # 32-byte Spill
	vmovdqu	%ymm2, -112(%rsp)               # 32-byte Spill
	cmovel	%ebp, %r10d
	kmovd	%r15d, %k7
	movq	632(%rsp), %r15
	movq	608(%rsp), %rbp
	kmovd	%r10d, %k1
	movq	$-8, %r10
	.p2align	4
.LBB4_1:                                # =>This Inner Loop Header: Depth=1
	vpcmpeqd	%ymm4, %ymm4, %ymm4
	vpaddd	32(%r9,%r10,4), %ymm4, %ymm1
	vmovupd	64(%rdx,%r10,8), %zmm0
	vpbroadcastd	.LCPI4_0(%rip), %ymm6   # ymm6 = [18,18,18,18,18,18,18,18]
	kxnorw	%k0, %k0, %k2
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm5, %xmm5, %xmm5
	movq	656(%rsp), %r11
	vpmaxsd	.LCPI4_18(%rip), %ymm1, %ymm2
	vpcmpgtd	%ymm1, %ymm6, %k3
	vpminsd	%ymm6, %ymm2, %ymm30
	vpsubd	%ymm4, %ymm30, %ymm2
	vgatherdpd	(%rdi,%ymm2,8), %zmm3 {%k2}
	vcmpunordpd	%zmm5, %zmm0, %k2
	vcmplepd	%zmm0, %zmm3, %k3 {%k3}
	vxorpd	%xmm3, %xmm3, %xmm3
	vmovdqa32	%ymm2, %ymm30 {%k3}
	vmovdqa32	%ymm6, %ymm30 {%k2}
	vpsubd	%ymm4, %ymm30, %ymm22
	kxnorw	%k0, %k0, %k2
	vxorpd	%xmm2, %xmm2, %xmm2
	kxnorw	%k0, %k0, %k3
	vmovdqu	-48(%rsp), %ymm6                # 32-byte Reload
	vpmovzxdq	%ymm22, %zmm1           # zmm1 = ymm22[0],zero,ymm22[1],zero,ymm22[2],zero,ymm22[3],zero,ymm22[4],zero,ymm22[5],zero,ymm22[6],zero,ymm22[7],zero
	vgatherdpd	(%rdi,%ymm30,8), %zmm2 {%k2}
	kxnorw	%k0, %k0, %k2
	vgatherqpd	(%rdi,%zmm1,8), %zmm3 {%k2}
	vcmpneqpd	144(%rsp), %zmm0, %k2   # 64-byte Folded Reload
	vsubpd	%zmm2, %zmm3, %zmm31
	vsubpd	%zmm0, %zmm3, %zmm3
	vsubpd	%zmm2, %zmm0, %zmm2
	vxorpd	%xmm0, %xmm0, %xmm0
	vdivpd	.LCPI4_1(%rip){1to8}, %zmm31, %zmm18
	vmovupd	%zmm31, 272(%rsp)               # 64-byte Spill
	vdivpd	%zmm31, %zmm2, %zmm11
	vmovdqu	112(%rsp), %ymm2                # 32-byte Reload
	vdivpd	%zmm31, %zmm3, %zmm24
	vmovdqu	-16(%rsp), %ymm3                # 32-byte Reload
	vdivpd	%zmm31, %zmm10, %zmm17
	vgatherqpd	(%rsi,%zmm1,8), %zmm0 {%k3}
	vmovdqu	-80(%rsp), %ymm1                # 32-byte Reload
	vmovupd	%zmm0, 464(%rsp)                # 64-byte Spill
	vpcmpeqd	%ymm1, %ymm30, %k3
	vpcmpeqd	%ymm1, %ymm22, %k4
	vmovdqu	80(%rsp), %ymm1                 # 32-byte Reload
	vmovapd	%zmm10, %zmm27 {%k4} {z}
	vmovapd	%zmm10, %zmm26 {%k3} {z}
	vpcmpeqd	%ymm2, %ymm30, %k3
	vpcmpeqd	%ymm2, %ymm22, %k4
	vmovdqu	48(%rsp), %ymm2                 # 32-byte Reload
	vmovapd	%zmm10, %zmm0 {%k3} {z}
	vmovapd	%zmm10, %zmm29 {%k4} {z}
	vmovupd	%zmm0, 400(%rsp)                # 64-byte Spill
	vmulpd	%zmm29, %zmm11, %zmm19
	vmulpd	%zmm27, %zmm11, %zmm16
	vmulpd	%zmm24, %zmm24, %zmm23
	vfmadd231pd	%zmm0, %zmm24, %zmm19   # zmm19 = (zmm24 * zmm0) + zmm19
	vfmadd231pd	%zmm26, %zmm24, %zmm16  # zmm16 = (zmm24 * zmm26) + zmm16
	vsubpd	%zmm26, %zmm27, %zmm26
	vpcmpeqd	%ymm1, %ymm30, %k3
	vpcmpeqd	%ymm1, %ymm22, %k4
	vmovdqu	16(%rsp), %ymm1                 # 32-byte Reload
	vmovupd	%zmm18, 208(%rsp)               # 64-byte Spill
	vmovapd	%zmm10, %zmm9 {%k4} {z}
	vmovapd	%zmm10, %zmm28 {%k3} {z}
	vpcmpeqd	%ymm2, %ymm30, %k3
	vpcmpeqd	%ymm2, %ymm22, %k4
	vmulpd	%zmm9, %zmm11, %zmm20
	vmovapd	%zmm10, %zmm0 {%k3} {z}
	vmovapd	%zmm10, %zmm13 {%k4} {z}
	vmulpd	%zmm13, %zmm11, %zmm21
	vmovupd	%zmm0, 336(%rsp)                # 64-byte Spill
	vsubpd	336(%rsp), %zmm13, %zmm13       # 64-byte Folded Reload
	vfmadd231pd	%zmm28, %zmm24, %zmm20  # zmm20 = (zmm24 * zmm28) + zmm20
	vfmadd231pd	%zmm0, %zmm24, %zmm21   # zmm21 = (zmm24 * zmm0) + zmm21
	vbroadcastsd	.LCPI4_3(%rip), %zmm0   # zmm0 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vpcmpeqd	%ymm1, %ymm30, %k3
	vpcmpeqd	%ymm1, %ymm22, %k4
	vmovapd	%zmm10, %zmm1 {%k4} {z}
	vmovapd	%zmm10, %zmm2 {%k3} {z}
	vpcmpeqd	%ymm3, %ymm30, %k3
	vpcmpeqd	%ymm3, %ymm22, %k4
	vmovdqu	-112(%rsp), %ymm3               # 32-byte Reload
	vmulpd	%zmm1, %zmm11, %zmm25
	vmovapd	%zmm10, %zmm5 {%k4} {z}
	vpcmpeqd	%ymm6, %ymm22, %k4
	vmovapd	%zmm10, %zmm4 {%k3} {z}
	vpcmpeqd	%ymm6, %ymm30, %k3
	vmulpd	%zmm5, %zmm11, %zmm8
	vmovapd	%zmm10, %zmm7 {%k4} {z}
	vmovapd	%zmm10, %zmm6 {%k3} {z}
	vmulpd	%zmm7, %zmm11, %zmm15
	vfmadd231pd	%zmm2, %zmm24, %zmm25   # zmm25 = (zmm24 * zmm2) + zmm25
	vsubpd	%zmm2, %zmm1, %zmm2
	vfmadd231pd	%zmm4, %zmm24, %zmm8    # zmm8 = (zmm24 * zmm4) + zmm8
	vsubpd	%zmm4, %zmm5, %zmm4
	vpaddd	.LCPI4_14(%rip){1to8}, %ymm30, %ymm5
	vfmadd231pd	%zmm6, %zmm24, %zmm15   # zmm15 = (zmm24 * zmm6) + zmm15
	vpcmpeqd	%ymm3, %ymm22, %k4
	vpcmpeqd	%ymm3, %ymm30, %k3
	vmovapd	%zmm10, %zmm3 {%k4} {z}
	vmulpd	%zmm3, %zmm11, %zmm22
	vmovapd	%zmm10, %zmm14 {%k3} {z}
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm14, %zmm24, %zmm22  # zmm22 = (zmm24 * zmm14) + zmm22
	vfmsub231pd	%zmm24, %zmm23, %zmm24  # zmm24 = (zmm23 * zmm24) - zmm24
	vfmsub213pd	%zmm10, %zmm0, %zmm23   # zmm23 = (zmm0 * zmm23) - zmm10
	vxorpd	%xmm0, %xmm0, %xmm0
	vgatherdpd	(%rsi,%ymm30,8), %zmm0 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm24, %zmm31, %zmm24
	vmulpd	%zmm23, %zmm18, %zmm12
	vxorpd	%xmm31, %xmm31, %xmm31
	vmulpd	%zmm24, %zmm18, %zmm27
	vpaddd	.LCPI4_4(%rip){1to8}, %ymm30, %ymm18
	vpaddd	.LCPI4_5(%rip){1to8}, %ymm30, %ymm24
	vmulpd	%zmm0, %zmm12, %zmm23
	vfmadd231pd	%zmm0, %zmm27, %zmm16   # zmm16 = (zmm27 * zmm0) + zmm16
	vfmsub231pd	%zmm26, %zmm17, %zmm23  # zmm23 = (zmm17 * zmm26) - zmm23
	vxorpd	%xmm26, %xmm26, %xmm26
	vpmovzxdq	%ymm18, %zmm0           # zmm0 = ymm18[0],zero,ymm18[1],zero,ymm18[2],zero,ymm18[3],zero,ymm18[4],zero,ymm18[5],zero,ymm18[6],zero,ymm18[7],zero
	vpaddd	.LCPI4_9(%rip){1to8}, %ymm30, %ymm18
	vgatherqpd	(%rsi,%zmm0,8), %zmm31 {%k3}
	vpmovzxdq	%ymm24, %zmm0           # zmm0 = ymm24[0],zero,ymm24[1],zero,ymm24[2],zero,ymm24[3],zero,ymm24[4],zero,ymm24[5],zero,ymm24[6],zero,ymm24[7],zero
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rsi,%zmm0,8), %zmm26 {%k3}
	vsubpd	400(%rsp), %zmm29, %zmm0        # 64-byte Folded Reload
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm29, %xmm29, %xmm29
	vmulpd	%zmm31, %zmm12, %zmm24
	vfmadd231pd	%zmm31, %zmm27, %zmm19  # zmm19 = (zmm27 * zmm31) + zmm19
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm0, %zmm17, %zmm24   # zmm24 = (zmm17 * zmm0) - zmm24
	vpaddd	.LCPI4_6(%rip){1to8}, %ymm30, %ymm0
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rsi,%zmm0,8), %zmm31 {%k3}
	vpaddd	.LCPI4_7(%rip){1to8}, %ymm30, %ymm0
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm31, %zmm27, %zmm20  # zmm20 = (zmm27 * zmm31) + zmm20
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rsi,%zmm0,8), %zmm29 {%k3}
	vsubpd	%zmm28, %zmm9, %zmm0
	vmulpd	%zmm31, %zmm12, %zmm9
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm31, %xmm31, %xmm31
	vxorpd	%xmm28, %xmm28, %xmm28
	vfmsub231pd	%zmm0, %zmm17, %zmm9    # zmm9 = (zmm17 * zmm0) - zmm9
	vpaddd	.LCPI4_8(%rip){1to8}, %ymm30, %ymm0
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rsi,%zmm0,8), %zmm31 {%k3}
	vpmovzxdq	%ymm18, %zmm0           # zmm0 = ymm18[0],zero,ymm18[1],zero,ymm18[2],zero,ymm18[3],zero,ymm18[4],zero,ymm18[5],zero,ymm18[6],zero,ymm18[7],zero
	vpaddd	.LCPI4_10(%rip){1to8}, %ymm30, %ymm18
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rsi,%zmm0,8), %zmm28 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm31, %zmm12, %zmm0
	vfmadd231pd	%zmm31, %zmm27, %zmm21  # zmm21 = (zmm27 * zmm31) + zmm21
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm13, %zmm17, %zmm0   # zmm0 = (zmm17 * zmm13) - zmm0
	vpmovzxdq	%ymm18, %zmm13          # zmm13 = ymm18[0],zero,ymm18[1],zero,ymm18[2],zero,ymm18[3],zero,ymm18[4],zero,ymm18[5],zero,ymm18[6],zero,ymm18[7],zero
	vgatherqpd	(%rsi,%zmm13,8), %zmm31 {%k3}
	vpaddd	.LCPI4_11(%rip){1to8}, %ymm30, %ymm13
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm31, %zmm12, %zmm1
	vfmadd231pd	%zmm31, %zmm27, %zmm25  # zmm25 = (zmm27 * zmm31) + zmm25
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm2, %zmm17, %zmm1    # zmm1 = (zmm17 * zmm2) - zmm1
	vpaddd	.LCPI4_12(%rip){1to8}, %ymm30, %ymm2
	vpmovzxdq	%ymm13, %zmm18          # zmm18 = ymm13[0],zero,ymm13[1],zero,ymm13[2],zero,ymm13[3],zero,ymm13[4],zero,ymm13[5],zero,ymm13[6],zero,ymm13[7],zero
	vpxor	%xmm13, %xmm13, %xmm13
	vgatherqpd	(%rsi,%zmm18,8), %zmm13 {%k3}
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm18, %xmm18, %xmm18
	vpmovzxdq	%ymm2, %zmm2            # zmm2 = ymm2[0],zero,ymm2[1],zero,ymm2[2],zero,ymm2[3],zero,ymm2[4],zero,ymm2[5],zero,ymm2[6],zero,ymm2[7],zero
	vgatherqpd	(%rsi,%zmm2,8), %zmm18 {%k3}
	vpaddd	.LCPI4_13(%rip){1to8}, %ymm30, %ymm2
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm18, %zmm27, %zmm8   # zmm8 = (zmm27 * zmm18) + zmm8
	vpmovzxdq	%ymm2, %zmm2            # zmm2 = ymm2[0],zero,ymm2[1],zero,ymm2[2],zero,ymm2[3],zero,ymm2[4],zero,ymm2[5],zero,ymm2[6],zero,ymm2[7],zero
	vgatherqpd	(%rsi,%zmm2,8), %zmm31 {%k3}
	vmulpd	%zmm18, %zmm12, %zmm2
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm18, %xmm18, %xmm18
	vfmsub231pd	%zmm4, %zmm17, %zmm2    # zmm2 = (zmm17 * zmm4) - zmm2
	vpmovzxdq	%ymm5, %zmm4            # zmm4 = ymm5[0],zero,ymm5[1],zero,ymm5[2],zero,ymm5[3],zero,ymm5[4],zero,ymm5[5],zero,ymm5[6],zero,ymm5[7],zero
	vsubpd	%zmm6, %zmm7, %zmm5
	vpaddd	.LCPI4_16(%rip){1to8}, %ymm30, %ymm6
	vxorpd	%xmm7, %xmm7, %xmm7
	vgatherqpd	(%rsi,%zmm4,8), %zmm18 {%k3}
	kxnorw	%k0, %k0, %k3
	vpcmpneqd	.LCPI4_0(%rip){1to8}, %ymm30, %k0
	vmulpd	%zmm18, %zmm12, %zmm4
	vfmadd231pd	%zmm18, %zmm27, %zmm15  # zmm15 = (zmm27 * zmm18) + zmm15
	vmovupd	464(%rsp), %zmm18               # 64-byte Reload
	vfmsub231pd	%zmm5, %zmm17, %zmm4    # zmm4 = (zmm17 * zmm5) - zmm4
	vpmovzxdq	%ymm6, %zmm5            # zmm5 = ymm6[0],zero,ymm6[1],zero,ymm6[2],zero,ymm6[3],zero,ymm6[4],zero,ymm6[5],zero,ymm6[6],zero,ymm6[7],zero
	vmovupd	64(%rcx,%r10,8), %zmm6
	vgatherqpd	(%rsi,%zmm5,8), %zmm7 {%k3}
	vsubpd	%zmm14, %zmm3, %zmm5
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm14, %xmm14, %xmm14
	vmulpd	%zmm7, %zmm12, %zmm3
	vfmadd231pd	%zmm7, %zmm27, %zmm22   # zmm22 = (zmm27 * zmm7) + zmm22
	vmulpd	%zmm11, %zmm11, %zmm7
	vmovupd	208(%rsp), %zmm27               # 64-byte Reload
	vxorpd	%xmm12, %xmm12, %xmm12
	vfmsub231pd	%zmm5, %zmm17, %zmm3    # zmm3 = (zmm17 * zmm5) - zmm3
	vpaddd	.LCPI4_15(%rip){1to8}, %ymm30, %ymm5
	vpaddd	.LCPI4_17(%rip){1to8}, %ymm30, %ymm30
	vfmsub231pd	%zmm11, %zmm7, %zmm11   # zmm11 = (zmm7 * zmm11) - zmm11
	vfmsub132pd	.LCPI4_3(%rip){1to8}, %zmm10, %zmm7 # zmm7 = (zmm7 * mem) - zmm10
	vmulpd	272(%rsp), %zmm11, %zmm11       # 64-byte Folded Reload
	vxorpd	%xmm17, %xmm17, %xmm17
	vpmovzxdq	%ymm5, %zmm5            # zmm5 = ymm5[0],zero,ymm5[1],zero,ymm5[2],zero,ymm5[3],zero,ymm5[4],zero,ymm5[5],zero,ymm5[6],zero,ymm5[7],zero
	vmulpd	%zmm11, %zmm27, %zmm11
	vmulpd	%zmm7, %zmm27, %zmm7
	vmovupd	64(%rax,%r10,8), %zmm27
	vgatherqpd	(%rsi,%zmm5,8), %zmm12 {%k3}
	vpmovzxdq	%ymm30, %zmm5           # zmm5 = ymm30[0],zero,ymm30[1],zero,ymm30[2],zero,ymm30[3],zero,ymm30[4],zero,ymm30[5],zero,ymm30[6],zero,ymm30[7],zero
	vmovupd	64(%r8,%r10,8), %zmm30
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm18, %zmm11, %zmm16  # zmm16 = (zmm11 * zmm18) + zmm16
	vfmadd231pd	%zmm26, %zmm11, %zmm19  # zmm19 = (zmm11 * zmm26) + zmm19
	vfmadd231pd	%zmm13, %zmm11, %zmm25  # zmm25 = (zmm11 * zmm13) + zmm25
	vfmadd231pd	%zmm29, %zmm11, %zmm20  # zmm20 = (zmm11 * zmm29) + zmm20
	vfmadd231pd	%zmm28, %zmm11, %zmm21  # zmm21 = (zmm11 * zmm28) + zmm21
	vfmadd231pd	%zmm31, %zmm11, %zmm8   # zmm8 = (zmm11 * zmm31) + zmm8
	vfmadd231pd	%zmm18, %zmm7, %zmm23   # zmm23 = (zmm7 * zmm18) + zmm23
	vfmadd231pd	%zmm26, %zmm7, %zmm24   # zmm24 = (zmm7 * zmm26) + zmm24
	vmovupd	64(%rbp,%r10,8), %zmm18
	vfmadd231pd	%zmm13, %zmm7, %zmm1    # zmm1 = (zmm7 * zmm13) + zmm1
	vmovupd	64(%r13,%r10,8), %zmm13
	vfmadd231pd	%zmm29, %zmm7, %zmm9    # zmm9 = (zmm7 * zmm29) + zmm9
	vmovupd	64(%r12,%r10,8), %zmm26
	vfmadd231pd	%zmm28, %zmm7, %zmm0    # zmm0 = (zmm7 * zmm28) + zmm0
	vfmadd231pd	%zmm31, %zmm7, %zmm2    # zmm2 = (zmm7 * zmm31) + zmm2
	vgatherqpd	(%rsi,%zmm5,8), %zmm14 {%k3}
	vcmpneqpd	%zmm17, %zmm6, %k3
	vfmadd231pd	%zmm12, %zmm7, %zmm4    # zmm4 = (zmm7 * zmm12) + zmm4
	vfmadd231pd	%zmm12, %zmm11, %zmm15  # zmm15 = (zmm11 * zmm12) + zmm15
	vmovupd	64(%r15,%r10,8), %zmm12
	vfmadd231pd	%zmm23, %zmm6, %zmm16   # zmm16 = (zmm6 * zmm23) + zmm16
	vfmadd231pd	%zmm24, %zmm6, %zmm19   # zmm19 = (zmm6 * zmm24) + zmm19
	vfmadd231pd	%zmm9, %zmm6, %zmm20    # zmm20 = (zmm6 * zmm9) + zmm20
	vfmadd231pd	%zmm0, %zmm6, %zmm21    # zmm21 = (zmm6 * zmm0) + zmm21
	vfmadd231pd	%zmm1, %zmm6, %zmm25    # zmm25 = (zmm6 * zmm1) + zmm25
	vfmadd231pd	%zmm2, %zmm6, %zmm8     # zmm8 = (zmm6 * zmm2) + zmm8
	vcmpneqpd	%zmm17, %zmm30, %k4
	vmulpd	%zmm23, %zmm27, %zmm17
	vfmadd231pd	%zmm7, %zmm14, %zmm3    # zmm3 = (zmm14 * zmm7) + zmm3
	vfmadd231pd	%zmm14, %zmm11, %zmm22  # zmm22 = (zmm11 * zmm14) + zmm22
	vmovupd	64(%r14,%r10,8), %zmm7
	vmovupd	64(%rbx,%r10,8), %zmm11
	vfmadd231pd	%zmm4, %zmm6, %zmm15    # zmm15 = (zmm6 * zmm4) + zmm15
	korb	%k4, %k3, %k3
	kmovw	-114(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm9, %zmm13, %zmm9
	vmulpd	%zmm0, %zmm26, %zmm0
	korb	%k3, %k2, %k3
	korb	%k0, %k3, %k3
	vmulpd	%zmm1, %zmm12, %zmm1
	vfmadd231pd	%zmm6, %zmm3, %zmm22    # zmm22 = (zmm3 * zmm6) + zmm22
	vmovapd	%zmm27, %zmm14 {%k4} {z}
	kmovw	-116(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm16, %zmm27, %zmm14 {%k3}
	vmovapd	%zmm18, %zmm16 {%k4} {z}
	vmulpd	%zmm19, %zmm18, %zmm16 {%k3}
	vmulpd	%zmm24, %zmm18, %zmm18
	kmovw	-118(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm18, %zmm30, %zmm18
	vmovapd	%zmm13, %zmm19 {%k4} {z}
	kmovw	-120(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm20, %zmm13, %zmm19 {%k3}
	vfmadd231pd	%zmm17, %zmm30, %zmm18  # zmm18 = (zmm30 * zmm17) + zmm18
	vfmadd213pd	%zmm18, %zmm30, %zmm9   # zmm9 = (zmm30 * zmm9) + zmm18
	vmovapd	%zmm26, %zmm20 {%k4} {z}
	vmulpd	%zmm21, %zmm26, %zmm20 {%k3}
	vmovapd	%zmm12, %zmm21 {%k5} {z}
	vmulpd	%zmm25, %zmm12, %zmm21 {%k3}
	vmovapd	%zmm7, %zmm25 {%k6} {z}
	vmulpd	%zmm8, %zmm7, %zmm25 {%k3}
	vmovapd	%zmm11, %zmm8 {%k7} {z}
	vmulpd	%zmm15, %zmm11, %zmm8 {%k3}
	vmovupd	64(%r11,%r10,8), %zmm15
	movq	664(%rsp), %r11
	vfmadd213pd	%zmm9, %zmm30, %zmm0    # zmm0 = (zmm30 * zmm0) + zmm9
	vfmadd213pd	%zmm0, %zmm30, %zmm1    # zmm1 = (zmm30 * zmm1) + zmm0
	vmulpd	%zmm2, %zmm7, %zmm0
	vaddpd	%zmm16, %zmm14, %zmm2
	vmovapd	%zmm15, %zmm6 {%k1} {z}
	vmulpd	%zmm22, %zmm15, %zmm6 {%k3}
	vfmadd213pd	%zmm1, %zmm30, %zmm0    # zmm0 = (zmm30 * zmm0) + zmm1
	vmulpd	%zmm4, %zmm11, %zmm1
	vfmadd213pd	%zmm0, %zmm30, %zmm1    # zmm1 = (zmm30 * zmm1) + zmm0
	vmulpd	%zmm3, %zmm15, %zmm0
	vfmadd213pd	%zmm1, %zmm30, %zmm0 {%k2} {z} # zmm0 {%k2} {z} = (zmm30 * zmm0) + zmm1
	vaddpd	%zmm19, %zmm2, %zmm1
	vaddpd	%zmm20, %zmm1, %zmm1
	vaddpd	%zmm21, %zmm1, %zmm1
	vaddpd	%zmm25, %zmm1, %zmm1
	vaddpd	%zmm8, %zmm1, %zmm1
	vaddpd	%zmm6, %zmm1, %zmm1
	vmovupd	%zmm1, 64(%r11,%r10,8)
	movq	672(%rsp), %r11
	vmovupd	%zmm0, 64(%r11,%r10,8)
	addq	$8, %r10
	cmpq	$56, %r10
	jb	.LBB4_1
# %bb.2:
	addq	$536, %rsp                      # imm = 0x218
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end4:
	.size	vdw_accum_tile64_b8_first, .Lfunc_end4-vdw_accum_tile64_b8_first
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_pot_b8_first_plane
.LCPI5_0:
	.long	18                              # 0x12
.LCPI5_4:
	.long	20                              # 0x14
.LCPI5_5:
	.long	21                              # 0x15
.LCPI5_6:
	.long	40                              # 0x28
.LCPI5_7:
	.long	41                              # 0x29
.LCPI5_8:
	.long	60                              # 0x3c
.LCPI5_9:
	.long	61                              # 0x3d
.LCPI5_10:
	.long	80                              # 0x50
.LCPI5_11:
	.long	81                              # 0x51
.LCPI5_12:
	.long	100                             # 0x64
.LCPI5_13:
	.long	101                             # 0x65
.LCPI5_14:
	.long	120                             # 0x78
.LCPI5_15:
	.long	121                             # 0x79
.LCPI5_16:
	.long	140                             # 0x8c
.LCPI5_17:
	.long	141                             # 0x8d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI5_1:
	.quad	0x4018000000000000              # double 6
.LCPI5_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI5_3:
	.quad	0x4008000000000000              # double 3
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
.LCPI5_18:
	.zero	64
	.text
	.globl	vdw_accum_pot_b8_first_plane
	.p2align	4
	.type	vdw_accum_pot_b8_first_plane,@function
vdw_accum_pot_b8_first_plane:           # @vdw_accum_pot_b8_first_plane
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	subq	$664, %rsp                      # imm = 0x298
	movl	728(%rsp), %r10d
	movq	%rdi, %r15
	movq	%r9, -88(%rsp)                  # 8-byte Spill
	movq	%rcx, %r14
	xorl	%edi, %edi
	movl	$255, %r9d
	movl	$0, %ecx
	movq	%r8, -80(%rsp)                  # 8-byte Spill
	movl	$0, %r8d
	movl	$0, %r11d
	movl	$0, %ebp
	movq	%r15, -56(%rsp)                 # 8-byte Spill
	leal	1(%r10), %eax
	cmpl	$19, %r10d
	leal	2(%r10), %r13d
	leal	3(%r10), %ebx
	leal	6(%r10), %r12d
	cmovel	%r9d, %ecx
	cmpl	$19, %eax
	movl	%eax, -48(%rsp)                 # 4-byte Spill
	leal	4(%r10), %eax
	movl	%ebx, 464(%rsp)                 # 4-byte Spill
	movl	%r12d, 336(%rsp)                # 4-byte Spill
	cmovel	%r9d, %r8d
	cmpl	$19, %r13d
	movl	%eax, -112(%rsp)                # 4-byte Spill
	cmovel	%r9d, %r11d
	cmpl	$19, %ebx
	movl	$0, %ebx
	cmovel	%r9d, %ebx
	cmpl	$19, %eax
	leal	5(%r10), %eax
	cmovel	%r9d, %ebp
	movl	%eax, 272(%rsp)                 # 4-byte Spill
	cmpl	$19, %eax
	movl	$0, %eax
	cmovel	%r9d, %eax
	cmpl	$19, %r12d
	movl	$0, %r12d
	cmovel	%r9d, %r12d
	movl	%r12d, 400(%rsp)                # 4-byte Spill
	leal	7(%r10), %r12d
	cmpl	$19, %r12d
	movl	%r12d, 528(%rsp)                # 4-byte Spill
	cmovel	%r9d, %edi
	testq	%r15, %r15
	jle	.LBB5_5
# %bb.1:                                # %.lr.ph
	vpbroadcastd	%r10d, %ymm4
	movl	-112(%rsp), %r10d               # 4-byte Reload
	kmovd	%ecx, %k1
	movl	-48(%rsp), %ecx                 # 4-byte Reload
	kmovd	%r11d, %k6
	movl	272(%rsp), %r11d                # 4-byte Reload
	vbroadcastsd	.LCPI5_1(%rip), %zmm11  # zmm11 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vbroadcastsd	.LCPI5_2(%rip), %zmm26  # zmm26 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vpbroadcastd	.LCPI5_0(%rip), %ymm3   # ymm3 = [18,18,18,18,18,18,18,18]
	kmovd	%eax, %k2
	vpbroadcastd	%r13d, %ymm6
	kmovd	%ebx, %k7
	movq	800(%rsp), %r9
	movq	784(%rsp), %r15
	movq	776(%rsp), %r12
	movq	768(%rsp), %r13
	movq	752(%rsp), %rax
	movq	736(%rsp), %rbx
	vpcmpeqd	%ymm8, %ymm8, %ymm8
	movq	$0, -96(%rsp)                   # 8-byte Folded Spill
	vxorpd	%xmm7, %xmm7, %xmm7
	kmovw	%k1, -114(%rsp)                 # 2-byte Spill
	kmovd	%r8d, %k1
	movl	464(%rsp), %r8d                 # 4-byte Reload
	kmovw	%k2, -116(%rsp)                 # 2-byte Spill
	vmovdqu	%ymm4, 240(%rsp)                # 32-byte Spill
	vmovdqu	%ymm6, 176(%rsp)                # 32-byte Spill
	kmovw	%k1, -122(%rsp)                 # 2-byte Spill
	kmovd	%ebp, %k1
	movq	760(%rsp), %rbp
	vpbroadcastd	%r10d, %ymm9
	movl	336(%rsp), %r10d                # 4-byte Reload
	vpbroadcastd	%ecx, %ymm5
	vpbroadcastd	%r11d, %ymm10
	movq	808(%rsp), %rcx
	movq	720(%rsp), %r11
	vpbroadcastd	%r8d, %ymm27
	movl	%edi, %r8d
	movq	792(%rsp), %rdi
	vmovdqu	%ymm5, 208(%rsp)                # 32-byte Spill
	vmovdqu	%ymm9, 112(%rsp)                # 32-byte Spill
	vmovdqu	%ymm10, 80(%rsp)                # 32-byte Spill
	vmovdqu64	%ymm27, 144(%rsp)       # 32-byte Spill
	vpbroadcastd	%r10d, %ymm12
	movl	400(%rsp), %r10d                # 4-byte Reload
	movq	%rdi, -104(%rsp)                # 8-byte Spill
	movq	744(%rsp), %rdi
	vmovdqu	%ymm12, 48(%rsp)                # 32-byte Spill
	kmovd	%r10d, %k2
	movl	528(%rsp), %r10d                # 4-byte Reload
	kmovw	%k2, -118(%rsp)                 # 2-byte Spill
	kmovd	%r8d, %k2
	kmovw	%k2, -120(%rsp)                 # 2-byte Spill
	vpbroadcastd	%r10d, %ymm17
	vmovdqu64	%ymm17, 16(%rsp)        # 32-byte Spill
	.p2align	4
.LBB5_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB5_3 Depth 2
	vbroadcastsd	152(%rsi), %zmm0
	movq	%r14, -72(%rsp)                 # 8-byte Spill
	movq	%rcx, -64(%rsp)                 # 8-byte Spill
	movq	-88(%rsp), %rcx                 # 8-byte Reload
	movq	-104(%rsp), %r14                # 8-byte Reload
	movq	%r9, -112(%rsp)                 # 8-byte Spill
	movq	$-8, %r9
	vmovups	%zmm0, 592(%rsp)                # 64-byte Spill
	.p2align	4
.LBB5_3:                                #   Parent Loop BB5_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vpaddd	32(%r11,%r9,4), %ymm8, %ymm1
	movq	-72(%rsp), %r8                  # 8-byte Reload
	vpxor	%xmm2, %xmm2, %xmm2
	kxnorw	%k0, %k0, %k2
	kmovq	%k7, %k5
	kmovq	%k6, %k7
	vpcmpltd	.LCPI5_0(%rip){1to8}, %ymm1, %k3
	vmovupd	64(%r8,%r9,8), %zmm0
	movq	-80(%rsp), %r8                  # 8-byte Reload
	vpmaxsd	%ymm2, %ymm1, %ymm2
	vpbroadcastd	.LCPI5_0(%rip), %ymm1   # ymm1 = [18,18,18,18,18,18,18,18]
	vpminsd	%ymm3, %ymm2, %ymm30
	vpxor	%xmm3, %xmm3, %xmm3
	vpsubd	%ymm8, %ymm30, %ymm2
	vgatherdpd	(%rsi,%ymm2,8), %zmm3 {%k2}
	vcmpunordpd	%zmm7, %zmm0, %k2
	vcmplepd	%zmm0, %zmm3, %k3 {%k3}
	vxorpd	%xmm3, %xmm3, %xmm3
	vmovdqa32	%ymm2, %ymm30 {%k3}
	vmovdqa32	%ymm1, %ymm30 {%k2}
	vpsubd	%ymm8, %ymm30, %ymm21
	kxnorw	%k0, %k0, %k2
	vxorpd	%xmm2, %xmm2, %xmm2
	kxnorw	%k0, %k0, %k3
	vpmovzxdq	%ymm21, %zmm1           # zmm1 = ymm21[0],zero,ymm21[1],zero,ymm21[2],zero,ymm21[3],zero,ymm21[4],zero,ymm21[5],zero,ymm21[6],zero,ymm21[7],zero
	vgatherdpd	(%rsi,%ymm30,8), %zmm2 {%k2}
	kxnorw	%k0, %k0, %k2
	vpcmpeqd	%ymm4, %ymm21, %k4
	vgatherqpd	(%rsi,%zmm1,8), %zmm3 {%k2}
	vcmpneqpd	592(%rsp), %zmm0, %k2   # 64-byte Folded Reload
	vsubpd	%zmm2, %zmm3, %zmm7
	vsubpd	%zmm2, %zmm0, %zmm2
	vsubpd	%zmm0, %zmm3, %zmm3
	vxorpd	%xmm0, %xmm0, %xmm0
	vdivpd	%zmm11, %zmm7, %zmm31
	vdivpd	%zmm7, %zmm2, %zmm11
	vdivpd	%zmm7, %zmm3, %zmm23
	vmovupd	%zmm7, -48(%rsp)                # 64-byte Spill
	vdivpd	%zmm7, %zmm26, %zmm16
	vmovapd	%zmm26, %zmm7
	vgatherqpd	(%rdx,%zmm1,8), %zmm0 {%k3}
	vpcmpeqd	%ymm4, %ymm30, %k3
	vmovapd	%zmm26, %zmm25 {%k3} {z}
	vmovapd	%zmm26, %zmm26 {%k4} {z}
	vpcmpeqd	%ymm5, %ymm21, %k4
	vpcmpeqd	%ymm5, %ymm30, %k3
	vmovapd	%zmm7, %zmm28 {%k4} {z}
	vpcmpeqd	%ymm6, %ymm21, %k4
	vmovapd	%zmm7, %zmm8 {%k4} {z}
	vpcmpeqd	%ymm27, %ymm21, %k4
	vmovapd	%zmm7, %zmm1 {%k4} {z}
	vpcmpeqd	%ymm9, %ymm21, %k4
	vmovupd	%zmm0, 528(%rsp)                # 64-byte Spill
	vmovapd	%zmm7, %zmm0 {%k3} {z}
	vpcmpeqd	%ymm6, %ymm30, %k3
	vmovapd	%zmm7, %zmm3 {%k4} {z}
	vpcmpeqd	%ymm10, %ymm21, %k4
	vmovupd	%zmm0, 464(%rsp)                # 64-byte Spill
	vmovapd	%zmm7, %zmm29 {%k3} {z}
	vpcmpeqd	%ymm27, %ymm30, %k3
	vmovapd	%zmm7, %zmm4 {%k4} {z}
	vpcmpeqd	%ymm12, %ymm21, %k4
	vmovapd	%zmm7, %zmm2 {%k3} {z}
	vpcmpeqd	%ymm9, %ymm30, %k3
	vmovapd	%zmm7, %zmm5 {%k4} {z}
	vmovupd	%zmm2, 400(%rsp)                # 64-byte Spill
	vpcmpeqd	%ymm17, %ymm21, %k4
	vmulpd	%zmm1, %zmm11, %zmm20
	vmulpd	%zmm28, %zmm11, %zmm18
	vmulpd	%zmm26, %zmm11, %zmm15
	vmulpd	%zmm8, %zmm11, %zmm19
	vmulpd	%zmm23, %zmm23, %zmm22
	vmulpd	%zmm3, %zmm11, %zmm24
	vmulpd	%zmm4, %zmm11, %zmm14
	vmulpd	%zmm5, %zmm11, %zmm13
	vmovupd	%zmm31, 272(%rsp)               # 64-byte Spill
	vsubpd	464(%rsp), %zmm28, %zmm28       # 64-byte Folded Reload
	vsubpd	400(%rsp), %zmm1, %zmm1         # 64-byte Folded Reload
	vfmadd231pd	%zmm2, %zmm23, %zmm20   # zmm20 = (zmm23 * zmm2) + zmm20
	vmovapd	%zmm7, %zmm2 {%k3} {z}
	vpcmpeqd	%ymm10, %ymm30, %k3
	vfmadd231pd	%zmm25, %zmm23, %zmm15  # zmm15 = (zmm23 * zmm25) + zmm15
	vfmadd231pd	%zmm0, %zmm23, %zmm18   # zmm18 = (zmm23 * zmm0) + zmm18
	vfmadd231pd	%zmm2, %zmm23, %zmm24   # zmm24 = (zmm23 * zmm2) + zmm24
	vfmadd231pd	%zmm29, %zmm23, %zmm19  # zmm19 = (zmm23 * zmm29) + zmm19
	vmovapd	%zmm31, %zmm0
	vsubpd	%zmm25, %zmm26, %zmm25
	vsubpd	%zmm2, %zmm3, %zmm2
	vxorpd	%xmm3, %xmm3, %xmm3
	vmovapd	%zmm7, %zmm9 {%k3} {z}
	vpcmpeqd	%ymm12, %ymm30, %k3
	vmovapd	%zmm7, %zmm12 {%k4} {z}
	vmulpd	%zmm12, %zmm11, %zmm21
	vfmadd231pd	%zmm9, %zmm23, %zmm14   # zmm14 = (zmm23 * zmm9) + zmm14
	vsubpd	%zmm9, %zmm4, %zmm4
	vxorpd	%xmm9, %xmm9, %xmm9
	vmovapd	%zmm7, %zmm6 {%k3} {z}
	vpcmpeqd	%ymm17, %ymm30, %k3
	vfmadd231pd	%zmm6, %zmm23, %zmm13   # zmm13 = (zmm23 * zmm6) + zmm13
	vmovapd	%zmm7, %zmm10 {%k3} {z}
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm10, %zmm23, %zmm21  # zmm21 = (zmm23 * zmm10) + zmm21
	vfmsub231pd	%zmm23, %zmm22, %zmm23  # zmm23 = (zmm22 * zmm23) - zmm23
	vfmsub132pd	.LCPI5_3(%rip){1to8}, %zmm7, %zmm22 # zmm22 = (zmm22 * mem) - zmm7
	vmulpd	-48(%rsp), %zmm23, %zmm23       # 64-byte Folded Reload
	vmulpd	%zmm23, %zmm0, %zmm26
	vpaddd	.LCPI5_4(%rip){1to8}, %ymm30, %ymm23
	vpaddd	.LCPI5_5(%rip){1to8}, %ymm30, %ymm0
	vmulpd	%zmm22, %zmm31, %zmm27
	vxorpd	%xmm31, %xmm31, %xmm31
	vgatherdpd	(%rdx,%ymm30,8), %zmm31 {%k3}
	kxnorw	%k0, %k0, %k3
	vpaddd	.LCPI5_8(%rip){1to8}, %ymm30, %ymm22
	vmulpd	%zmm31, %zmm27, %zmm17
	vfmadd231pd	%zmm31, %zmm26, %zmm15  # zmm15 = (zmm26 * zmm31) + zmm15
	vxorpd	%xmm31, %xmm31, %xmm31
	vpmovzxdq	%ymm23, %zmm23          # zmm23 = ymm23[0],zero,ymm23[1],zero,ymm23[2],zero,ymm23[3],zero,ymm23[4],zero,ymm23[5],zero,ymm23[6],zero,ymm23[7],zero
	vfmsub231pd	%zmm25, %zmm16, %zmm17  # zmm17 = (zmm16 * zmm25) - zmm17
	vxorpd	%xmm25, %xmm25, %xmm25
	vmovupd	%zmm17, 336(%rsp)               # 64-byte Spill
	vxorpd	%xmm17, %xmm17, %xmm17
	vgatherqpd	(%rdx,%zmm23,8), %zmm31 {%k3}
	vpmovzxdq	%ymm0, %zmm23           # zmm23 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vpaddd	.LCPI5_6(%rip){1to8}, %ymm30, %ymm0
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rdx,%zmm23,8), %zmm25 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm31, %zmm27, %zmm23
	vfmadd231pd	%zmm31, %zmm26, %zmm18  # zmm18 = (zmm26 * zmm31) + zmm18
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm28, %zmm16, %zmm23  # zmm23 = (zmm16 * zmm28) - zmm23
	vpmovzxdq	%ymm0, %zmm28           # zmm28 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rdx,%zmm28,8), %zmm31 {%k3}
	vpaddd	.LCPI5_7(%rip){1to8}, %ymm30, %ymm28
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm31, %zmm26, %zmm19  # zmm19 = (zmm26 * zmm31) + zmm19
	vpmovzxdq	%ymm28, %zmm0           # zmm0 = ymm28[0],zero,ymm28[1],zero,ymm28[2],zero,ymm28[3],zero,ymm28[4],zero,ymm28[5],zero,ymm28[6],zero,ymm28[7],zero
	vpxord	%xmm28, %xmm28, %xmm28
	vgatherqpd	(%rdx,%zmm0,8), %zmm28 {%k3}
	vsubpd	%zmm29, %zmm8, %zmm0
	vmulpd	%zmm31, %zmm27, %zmm8
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm31, %xmm31, %xmm31
	vxorpd	%xmm29, %xmm29, %xmm29
	vfmsub231pd	%zmm0, %zmm16, %zmm8    # zmm8 = (zmm16 * zmm0) - zmm8
	vpmovzxdq	%ymm22, %zmm0           # zmm0 = ymm22[0],zero,ymm22[1],zero,ymm22[2],zero,ymm22[3],zero,ymm22[4],zero,ymm22[5],zero,ymm22[6],zero,ymm22[7],zero
	vgatherqpd	(%rdx,%zmm0,8), %zmm31 {%k3}
	vpaddd	.LCPI5_9(%rip){1to8}, %ymm30, %ymm0
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm31, %zmm27, %zmm22
	vfmadd231pd	%zmm31, %zmm26, %zmm20  # zmm20 = (zmm26 * zmm31) + zmm20
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm1, %zmm16, %zmm22   # zmm22 = (zmm16 * zmm1) - zmm22
	vpaddd	.LCPI5_10(%rip){1to8}, %ymm30, %ymm1
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rdx,%zmm0,8), %zmm29 {%k3}
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm0, %xmm0, %xmm0
	vpmovzxdq	%ymm1, %zmm1            # zmm1 = ymm1[0],zero,ymm1[1],zero,ymm1[2],zero,ymm1[3],zero,ymm1[4],zero,ymm1[5],zero,ymm1[6],zero,ymm1[7],zero
	vgatherqpd	(%rdx,%zmm1,8), %zmm17 {%k3}
	vpaddd	.LCPI5_11(%rip){1to8}, %ymm30, %ymm1
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm17, %zmm26, %zmm24  # zmm24 = (zmm26 * zmm17) + zmm24
	vpmovzxdq	%ymm1, %zmm1            # zmm1 = ymm1[0],zero,ymm1[1],zero,ymm1[2],zero,ymm1[3],zero,ymm1[4],zero,ymm1[5],zero,ymm1[6],zero,ymm1[7],zero
	vgatherqpd	(%rdx,%zmm1,8), %zmm31 {%k3}
	vmulpd	%zmm17, %zmm27, %zmm1
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm17, %xmm17, %xmm17
	vfmsub231pd	%zmm2, %zmm16, %zmm1    # zmm1 = (zmm16 * zmm2) - zmm1
	vpaddd	.LCPI5_12(%rip){1to8}, %ymm30, %ymm2
	vpmovzxdq	%ymm2, %zmm2            # zmm2 = ymm2[0],zero,ymm2[1],zero,ymm2[2],zero,ymm2[3],zero,ymm2[4],zero,ymm2[5],zero,ymm2[6],zero,ymm2[7],zero
	vgatherqpd	(%rdx,%zmm2,8), %zmm3 {%k3}
	vpaddd	.LCPI5_13(%rip){1to8}, %ymm30, %ymm2
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm3, %zmm26, %zmm14   # zmm14 = (zmm26 * zmm3) + zmm14
	vpmovzxdq	%ymm2, %zmm2            # zmm2 = ymm2[0],zero,ymm2[1],zero,ymm2[2],zero,ymm2[3],zero,ymm2[4],zero,ymm2[5],zero,ymm2[6],zero,ymm2[7],zero
	vgatherqpd	(%rdx,%zmm2,8), %zmm17 {%k3}
	vmulpd	%zmm3, %zmm27, %zmm2
	vpaddd	.LCPI5_14(%rip){1to8}, %ymm30, %ymm3
	kxnorw	%k0, %k0, %k3
	vfmsub231pd	%zmm4, %zmm16, %zmm2    # zmm2 = (zmm16 * zmm4) - zmm2
	vsubpd	%zmm6, %zmm5, %zmm4
	vsubpd	%zmm10, %zmm12, %zmm5
	vxorpd	%xmm10, %xmm10, %xmm10
	vmovupd	64(%r8,%r9,8), %zmm6
	vxorpd	%xmm12, %xmm12, %xmm12
	vpmovzxdq	%ymm3, %zmm3            # zmm3 = ymm3[0],zero,ymm3[1],zero,ymm3[2],zero,ymm3[3],zero,ymm3[4],zero,ymm3[5],zero,ymm3[6],zero,ymm3[7],zero
	vgatherqpd	(%rdx,%zmm3,8), %zmm0 {%k3}
	kxnorw	%k0, %k0, %k3
	vpcmpneqd	.LCPI5_0(%rip){1to8}, %ymm30, %k0
	vmulpd	%zmm0, %zmm27, %zmm3
	vfmadd231pd	%zmm0, %zmm26, %zmm13   # zmm13 = (zmm26 * zmm0) + zmm13
	vmulpd	%zmm11, %zmm11, %zmm0
	vfmsub231pd	%zmm4, %zmm16, %zmm3    # zmm3 = (zmm16 * zmm4) - zmm3
	vpaddd	.LCPI5_16(%rip){1to8}, %ymm30, %ymm4
	vfmsub231pd	%zmm11, %zmm0, %zmm11   # zmm11 = (zmm0 * zmm11) - zmm11
	vpmovzxdq	%ymm4, %zmm4            # zmm4 = ymm4[0],zero,ymm4[1],zero,ymm4[2],zero,ymm4[3],zero,ymm4[4],zero,ymm4[5],zero,ymm4[6],zero,ymm4[7],zero
	vgatherqpd	(%rdx,%zmm4,8), %zmm9 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm9, %zmm27, %zmm4
	vpaddd	.LCPI5_17(%rip){1to8}, %ymm30, %ymm27
	vfmadd231pd	%zmm9, %zmm26, %zmm21   # zmm21 = (zmm26 * zmm9) + zmm21
	vmovapd	%zmm7, %zmm26
	vfmsub231pd	%zmm5, %zmm16, %zmm4    # zmm4 = (zmm16 * zmm5) - zmm4
	vpaddd	.LCPI5_15(%rip){1to8}, %ymm30, %ymm16
	vpmovzxdq	%ymm16, %zmm5           # zmm5 = ymm16[0],zero,ymm16[1],zero,ymm16[2],zero,ymm16[3],zero,ymm16[4],zero,ymm16[5],zero,ymm16[6],zero,ymm16[7],zero
	vbroadcastsd	.LCPI5_3(%rip), %zmm16  # zmm16 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vgatherqpd	(%rdx,%zmm5,8), %zmm10 {%k3}
	vpmovzxdq	%ymm27, %zmm5           # zmm5 = ymm27[0],zero,ymm27[1],zero,ymm27[2],zero,ymm27[3],zero,ymm27[4],zero,ymm27[5],zero,ymm27[6],zero,ymm27[7],zero
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rdx,%zmm5,8), %zmm12 {%k3}
	vmovupd	64(%rcx,%r9,8), %zmm5
	vcmpneqpd	.LCPI5_18(%rip), %zmm6, %k3
	vcmpneqpd	.LCPI5_18(%rip), %zmm5, %k4
	vmulpd	-48(%rsp), %zmm11, %zmm9        # 64-byte Folded Reload
	vmovupd	272(%rsp), %zmm7                # 64-byte Reload
	vfmsub213pd	%zmm26, %zmm16, %zmm0   # zmm0 = (zmm16 * zmm0) - zmm26
	vmovupd	336(%rsp), %zmm27               # 64-byte Reload
	vmovupd	64(%rdi,%r9,8), %zmm16
	kmovw	-122(%rsp), %k6                 # 2-byte Reload
	vmovupd	64(%rbx,%r9,8), %zmm11
	movq	-112(%rsp), %r10                # 8-byte Reload
	movq	-64(%rsp), %r8                  # 8-byte Reload
	vmulpd	%zmm0, %zmm7, %zmm0
	korb	%k4, %k3, %k3
	kmovq	%k2, %k4
	vmulpd	%zmm9, %zmm7, %zmm9
	vmovupd	528(%rsp), %zmm7                # 64-byte Reload
	korb	%k3, %k2, %k3
	kmovw	-114(%rsp), %k2                 # 2-byte Reload
	vfmadd231pd	%zmm25, %zmm0, %zmm23   # zmm23 = (zmm0 * zmm25) + zmm23
	korb	%k0, %k3, %k3
	vfmadd231pd	%zmm28, %zmm0, %zmm8    # zmm8 = (zmm0 * zmm28) + zmm8
	vfmadd231pd	%zmm17, %zmm0, %zmm2    # zmm2 = (zmm0 * zmm17) + zmm2
	vfmadd231pd	%zmm0, %zmm12, %zmm4    # zmm4 = (zmm12 * zmm0) + zmm4
	vfmadd231pd	%zmm29, %zmm0, %zmm22   # zmm22 = (zmm0 * zmm29) + zmm22
	vfmadd231pd	%zmm31, %zmm0, %zmm1    # zmm1 = (zmm0 * zmm31) + zmm1
	vfmadd231pd	%zmm10, %zmm0, %zmm3    # zmm3 = (zmm0 * zmm10) + zmm3
	vfmadd231pd	%zmm25, %zmm9, %zmm18   # zmm18 = (zmm9 * zmm25) + zmm18
	vmovupd	64(%rax,%r9,8), %zmm25
	vfmadd231pd	%zmm28, %zmm9, %zmm19   # zmm19 = (zmm9 * zmm28) + zmm19
	vmovapd	%zmm16, %zmm28 {%k6} {z}
	vfmadd231pd	%zmm17, %zmm9, %zmm14   # zmm14 = (zmm9 * zmm17) + zmm14
	vfmadd231pd	%zmm12, %zmm9, %zmm21   # zmm21 = (zmm9 * zmm12) + zmm21
	vmovupd	64(%rbp,%r9,8), %zmm17
	vfmadd231pd	%zmm10, %zmm9, %zmm13   # zmm13 = (zmm9 * zmm10) + zmm13
	vfmadd231pd	%zmm29, %zmm9, %zmm20   # zmm20 = (zmm9 * zmm29) + zmm20
	vfmadd231pd	%zmm31, %zmm9, %zmm24   # zmm24 = (zmm9 * zmm31) + zmm24
	vmovupd	64(%r13,%r9,8), %zmm10
	kmovq	%k7, %k6
	vmovapd	%zmm11, %zmm12 {%k2} {z}
	kmovw	-116(%rsp), %k2                 # 2-byte Reload
	vfmadd231pd	%zmm23, %zmm6, %zmm18   # zmm18 = (zmm6 * zmm23) + zmm18
	vfmadd231pd	%zmm8, %zmm6, %zmm19    # zmm19 = (zmm6 * zmm8) + zmm19
	vfmadd231pd	%zmm1, %zmm6, %zmm24    # zmm24 = (zmm6 * zmm1) + zmm24
	vfmadd231pd	%zmm22, %zmm6, %zmm20   # zmm20 = (zmm6 * zmm22) + zmm20
	vfmadd231pd	%zmm2, %zmm6, %zmm14    # zmm14 = (zmm6 * zmm2) + zmm14
	vfmadd231pd	%zmm3, %zmm6, %zmm13    # zmm13 = (zmm6 * zmm3) + zmm13
	vfmadd231pd	%zmm6, %zmm4, %zmm21    # zmm21 = (zmm4 * zmm6) + zmm21
	vfmadd231pd	%zmm7, %zmm0, %zmm27    # zmm27 = (zmm0 * zmm7) + zmm27
	vfmadd231pd	%zmm7, %zmm9, %zmm15    # zmm15 = (zmm9 * zmm7) + zmm15
	vmovupd	64(%r12,%r9,8), %zmm0
	vmovupd	64(%r15,%r9,8), %zmm9
	vmulpd	%zmm18, %zmm16, %zmm28 {%k3}
	vmulpd	%zmm23, %zmm16, %zmm16
	vmulpd	%zmm8, %zmm25, %zmm8
	vmulpd	%zmm22, %zmm17, %zmm7
	vmovapd	%zmm25, %zmm18 {%k7} {z}
	vmulpd	%zmm19, %zmm25, %zmm18 {%k3}
	vmovapd	%zmm17, %zmm19 {%k5} {z}
	vmulpd	%zmm20, %zmm17, %zmm19 {%k3}
	vmovapd	%zmm10, %zmm20 {%k1} {z}
	vmulpd	%zmm24, %zmm10, %zmm20 {%k3}
	vmulpd	%zmm1, %zmm10, %zmm1
	vmovdqu64	16(%rsp), %ymm17        # 32-byte Reload
	vmovdqu	80(%rsp), %ymm10                # 32-byte Reload
	kmovq	%k5, %k7
	vfmadd231pd	%zmm27, %zmm6, %zmm15   # zmm15 = (zmm6 * zmm27) + zmm15
	vmulpd	%zmm16, %zmm5, %zmm16
	vmulpd	%zmm15, %zmm11, %zmm12 {%k3}
	vmulpd	%zmm27, %zmm11, %zmm11
	vmovapd	%zmm0, %zmm24 {%k2} {z}
	kmovw	-118(%rsp), %k2                 # 2-byte Reload
	vmulpd	%zmm14, %zmm0, %zmm24 {%k3}
	vmulpd	%zmm2, %zmm0, %zmm0
	vmovdqu64	144(%rsp), %ymm27       # 32-byte Reload
	vfmadd231pd	%zmm11, %zmm5, %zmm16   # zmm16 = (zmm5 * zmm11) + zmm16
	vaddpd	%zmm28, %zmm12, %zmm2
	vbroadcastsd	.LCPI5_1(%rip), %zmm11  # zmm11 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vmovdqu	48(%rsp), %ymm12                # 32-byte Reload
	vmovapd	%zmm9, %zmm14 {%k2} {z}
	vmulpd	%zmm13, %zmm9, %zmm14 {%k3}
	vmovupd	64(%r14,%r9,8), %zmm13
	kmovw	-120(%rsp), %k2                 # 2-byte Reload
	vfmadd213pd	%zmm16, %zmm5, %zmm8    # zmm8 = (zmm5 * zmm8) + zmm16
	vfmadd213pd	%zmm8, %zmm5, %zmm7     # zmm7 = (zmm5 * zmm7) + zmm8
	vpcmpeqd	%ymm8, %ymm8, %ymm8
	vmovapd	%zmm13, %zmm6 {%k2} {z}
	vmulpd	%zmm21, %zmm13, %zmm6 {%k3}
	vfmadd213pd	%zmm7, %zmm5, %zmm1     # zmm1 = (zmm5 * zmm1) + zmm7
	vxorpd	%xmm7, %xmm7, %xmm7
	vfmadd213pd	%zmm1, %zmm5, %zmm0     # zmm0 = (zmm5 * zmm0) + zmm1
	vmulpd	%zmm3, %zmm9, %zmm1
	vpbroadcastd	.LCPI5_0(%rip), %ymm3   # ymm3 = [18,18,18,18,18,18,18,18]
	vmovdqu	112(%rsp), %ymm9                # 32-byte Reload
	vfmadd213pd	%zmm0, %zmm5, %zmm1     # zmm1 = (zmm5 * zmm1) + zmm0
	vmulpd	%zmm4, %zmm13, %zmm0
	vmovdqu	240(%rsp), %ymm4                # 32-byte Reload
	vfmadd213pd	%zmm1, %zmm5, %zmm0 {%k4} {z} # zmm0 {%k4} {z} = (zmm5 * zmm0) + zmm1
	vaddpd	%zmm18, %zmm2, %zmm1
	vmovdqu	208(%rsp), %ymm5                # 32-byte Reload
	vaddpd	%zmm19, %zmm1, %zmm1
	vaddpd	%zmm20, %zmm1, %zmm1
	vaddpd	%zmm24, %zmm1, %zmm1
	vaddpd	%zmm14, %zmm1, %zmm1
	vaddpd	%zmm6, %zmm1, %zmm1
	vmovdqu	176(%rsp), %ymm6                # 32-byte Reload
	vmovupd	%zmm1, 64(%r10,%r9,8)
	vmovupd	%zmm0, 64(%r8,%r9,8)
	addq	$8, %r9
	cmpq	$56, %r9
	jb	.LBB5_3
# %bb.4:                                #   in Loop: Header=BB5_2 Depth=1
	addq	$512, %r14                      # imm = 0x200
	movq	-96(%rsp), %r9                  # 8-byte Reload
	movq	-64(%rsp), %r8                  # 8-byte Reload
	movq	-112(%rsp), %r10                # 8-byte Reload
	addq	$512, -80(%rsp)                 # 8-byte Folded Spill
                                        # imm = 0x200
	addq	$512, %rcx                      # imm = 0x200
	addq	$512, %r15                      # imm = 0x200
	addq	$512, %r12                      # imm = 0x200
	addq	$512, %r13                      # imm = 0x200
	addq	$512, %rbp                      # imm = 0x200
	addq	$512, %rax                      # imm = 0x200
	addq	$512, %rdi                      # imm = 0x200
	addq	$512, %rbx                      # imm = 0x200
	addq	$256, %r11                      # imm = 0x100
	movq	%r14, -104(%rsp)                # 8-byte Spill
	movq	-72(%rsp), %r14                 # 8-byte Reload
	movq	%rcx, -88(%rsp)                 # 8-byte Spill
	addq	$64, %r9
	addq	$512, %r8                       # imm = 0x200
	addq	$512, %r10                      # imm = 0x200
	addq	$512, %r14                      # imm = 0x200
	movq	%r8, %rcx
	movq	%r9, -96(%rsp)                  # 8-byte Spill
	cmpq	-56(%rsp), %r9                  # 8-byte Folded Reload
	movq	%r10, %r9
	jl	.LBB5_2
.LBB5_5:                                # %._crit_edge
	addq	$664, %rsp                      # imm = 0x298
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end5:
	.size	vdw_accum_pot_b8_first_plane, .Lfunc_end5-vdw_accum_pot_b8_first_plane
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_tile64_b8_add
.LCPI6_0:
	.long	18                              # 0x12
.LCPI6_4:
	.long	20                              # 0x14
.LCPI6_5:
	.long	21                              # 0x15
.LCPI6_6:
	.long	40                              # 0x28
.LCPI6_7:
	.long	41                              # 0x29
.LCPI6_8:
	.long	60                              # 0x3c
.LCPI6_9:
	.long	61                              # 0x3d
.LCPI6_10:
	.long	80                              # 0x50
.LCPI6_11:
	.long	81                              # 0x51
.LCPI6_12:
	.long	100                             # 0x64
.LCPI6_13:
	.long	101                             # 0x65
.LCPI6_14:
	.long	120                             # 0x78
.LCPI6_15:
	.long	121                             # 0x79
.LCPI6_16:
	.long	140                             # 0x8c
.LCPI6_17:
	.long	141                             # 0x8d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI6_1:
	.quad	0x4018000000000000              # double 6
.LCPI6_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI6_3:
	.quad	0x4008000000000000              # double 3
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI6_18:
	.zero	32
	.text
	.globl	vdw_accum_tile64_b8_add
	.p2align	4
	.type	vdw_accum_tile64_b8_add,@function
vdw_accum_tile64_b8_add:                # @vdw_accum_tile64_b8_add
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	subq	$536, %rsp                      # imm = 0x218
	movl	592(%rsp), %r11d
	xorl	%ebx, %ebx
	movl	$255, %ebp
	movl	$0, %r15d
	vbroadcastsd	.LCPI6_2(%rip), %zmm10  # zmm10 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	movq	672(%rsp), %rax
	movq	664(%rsp), %r10
	movq	624(%rsp), %r12
	movq	616(%rsp), %r13
	cmpl	$19, %r11d
	vpbroadcastd	%r11d, %ymm1
	cmovel	%ebp, %r15d
	vmovdqu	%ymm1, -80(%rsp)                # 32-byte Spill
	vbroadcastsd	152(%rdi), %zmm1
	kmovd	%r15d, %k1
	leal	1(%r11), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -114(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 112(%rsp)                # 32-byte Spill
	kmovd	%r15d, %k1
	leal	2(%r11), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -116(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 80(%rsp)                 # 32-byte Spill
	kmovd	%r15d, %k1
	leal	3(%r11), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -118(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 48(%rsp)                 # 32-byte Spill
	vmovupd	%zmm1, 144(%rsp)                # 64-byte Spill
	kmovd	%r15d, %k1
	leal	4(%r11), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	kmovw	%k1, -120(%rsp)                 # 2-byte Spill
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, 16(%rsp)                 # 32-byte Spill
	kmovd	%r15d, %k5
	leal	5(%r11), %r15d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	cmovel	%ebp, %r15d
	vmovdqu	%ymm0, -16(%rsp)                # 32-byte Spill
	kmovd	%r15d, %k6
	leal	6(%r11), %r15d
	addl	$7, %r11d
	vpbroadcastd	%r15d, %ymm0
	cmpl	$19, %r15d
	movl	$0, %r15d
	vpbroadcastd	%r11d, %ymm2
	cmovel	%ebp, %r15d
	cmpl	$19, %r11d
	movq	600(%rsp), %r11
	vmovdqu	%ymm0, -48(%rsp)                # 32-byte Spill
	vmovdqu	%ymm2, -112(%rsp)               # 32-byte Spill
	cmovel	%ebp, %ebx
	kmovd	%r15d, %k7
	movq	632(%rsp), %r15
	movq	608(%rsp), %rbp
	kmovd	%ebx, %k1
	movq	$-8, %rbx
	.p2align	4
.LBB6_1:                                # =>This Inner Loop Header: Depth=1
	vpcmpeqd	%ymm4, %ymm4, %ymm4
	vpaddd	32(%r9,%rbx,4), %ymm4, %ymm1
	vmovupd	64(%rdx,%rbx,8), %zmm0
	vpbroadcastd	.LCPI6_0(%rip), %ymm6   # ymm6 = [18,18,18,18,18,18,18,18]
	kxnorw	%k0, %k0, %k2
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm5, %xmm5, %xmm5
	movq	640(%rsp), %r14
	vpmaxsd	.LCPI6_18(%rip), %ymm1, %ymm2
	vpcmpgtd	%ymm1, %ymm6, %k3
	vpminsd	%ymm6, %ymm2, %ymm30
	vpsubd	%ymm4, %ymm30, %ymm2
	vgatherdpd	(%rdi,%ymm2,8), %zmm3 {%k2}
	vcmpunordpd	%zmm5, %zmm0, %k2
	vcmplepd	%zmm0, %zmm3, %k3 {%k3}
	vxorpd	%xmm3, %xmm3, %xmm3
	vmovdqa32	%ymm2, %ymm30 {%k3}
	vmovdqa32	%ymm6, %ymm30 {%k2}
	vpsubd	%ymm4, %ymm30, %ymm22
	kxnorw	%k0, %k0, %k2
	vxorpd	%xmm2, %xmm2, %xmm2
	kxnorw	%k0, %k0, %k3
	vmovdqu	-48(%rsp), %ymm6                # 32-byte Reload
	vpmovzxdq	%ymm22, %zmm1           # zmm1 = ymm22[0],zero,ymm22[1],zero,ymm22[2],zero,ymm22[3],zero,ymm22[4],zero,ymm22[5],zero,ymm22[6],zero,ymm22[7],zero
	vgatherdpd	(%rdi,%ymm30,8), %zmm2 {%k2}
	kxnorw	%k0, %k0, %k2
	vgatherqpd	(%rdi,%zmm1,8), %zmm3 {%k2}
	vcmpneqpd	144(%rsp), %zmm0, %k2   # 64-byte Folded Reload
	vsubpd	%zmm2, %zmm3, %zmm31
	vsubpd	%zmm2, %zmm0, %zmm2
	vsubpd	%zmm0, %zmm3, %zmm3
	vxorpd	%xmm0, %xmm0, %xmm0
	vdivpd	.LCPI6_1(%rip){1to8}, %zmm31, %zmm18
	vmovupd	%zmm31, 272(%rsp)               # 64-byte Spill
	vdivpd	%zmm31, %zmm2, %zmm11
	vmovdqu	112(%rsp), %ymm2                # 32-byte Reload
	vdivpd	%zmm31, %zmm3, %zmm24
	vdivpd	%zmm31, %zmm10, %zmm17
	vgatherqpd	(%rsi,%zmm1,8), %zmm0 {%k3}
	vmovdqu	-80(%rsp), %ymm1                # 32-byte Reload
	vmovupd	%zmm0, 464(%rsp)                # 64-byte Spill
	vpcmpeqd	%ymm1, %ymm30, %k3
	vpcmpeqd	%ymm1, %ymm22, %k4
	vmovdqu	80(%rsp), %ymm1                 # 32-byte Reload
	vmovapd	%zmm10, %zmm27 {%k4} {z}
	vmovapd	%zmm10, %zmm26 {%k3} {z}
	vpcmpeqd	%ymm2, %ymm30, %k3
	vpcmpeqd	%ymm2, %ymm22, %k4
	vmovdqu	48(%rsp), %ymm2                 # 32-byte Reload
	vmovapd	%zmm10, %zmm0 {%k3} {z}
	vmovapd	%zmm10, %zmm29 {%k4} {z}
	vmovupd	%zmm0, 400(%rsp)                # 64-byte Spill
	vmulpd	%zmm29, %zmm11, %zmm19
	vmulpd	%zmm27, %zmm11, %zmm16
	vmulpd	%zmm24, %zmm24, %zmm23
	vfmadd231pd	%zmm0, %zmm24, %zmm19   # zmm19 = (zmm24 * zmm0) + zmm19
	vfmadd231pd	%zmm26, %zmm24, %zmm16  # zmm16 = (zmm24 * zmm26) + zmm16
	vsubpd	%zmm26, %zmm27, %zmm26
	vpcmpeqd	%ymm1, %ymm30, %k3
	vpcmpeqd	%ymm1, %ymm22, %k4
	vmovdqu	16(%rsp), %ymm1                 # 32-byte Reload
	vmovupd	%zmm18, 208(%rsp)               # 64-byte Spill
	vmovapd	%zmm10, %zmm9 {%k4} {z}
	vmovapd	%zmm10, %zmm28 {%k3} {z}
	vpcmpeqd	%ymm2, %ymm30, %k3
	vpcmpeqd	%ymm2, %ymm22, %k4
	vmovdqu	-16(%rsp), %ymm2                # 32-byte Reload
	vmulpd	%zmm9, %zmm11, %zmm20
	vmovapd	%zmm10, %zmm0 {%k3} {z}
	vmovapd	%zmm10, %zmm13 {%k4} {z}
	vmulpd	%zmm13, %zmm11, %zmm21
	vmovupd	%zmm0, 336(%rsp)                # 64-byte Spill
	vsubpd	336(%rsp), %zmm13, %zmm13       # 64-byte Folded Reload
	vfmadd231pd	%zmm28, %zmm24, %zmm20  # zmm20 = (zmm24 * zmm28) + zmm20
	vfmadd231pd	%zmm0, %zmm24, %zmm21   # zmm21 = (zmm24 * zmm0) + zmm21
	vbroadcastsd	.LCPI6_3(%rip), %zmm0   # zmm0 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vpcmpeqd	%ymm1, %ymm22, %k4
	vpcmpeqd	%ymm1, %ymm30, %k3
	vmovapd	%zmm10, %zmm3 {%k4} {z}
	vmovapd	%zmm10, %zmm1 {%k3} {z}
	vpcmpeqd	%ymm2, %ymm30, %k3
	vpcmpeqd	%ymm2, %ymm22, %k4
	vmovdqu	-112(%rsp), %ymm2               # 32-byte Reload
	vmulpd	%zmm3, %zmm11, %zmm25
	vsubpd	%zmm1, %zmm3, %zmm3
	vmovapd	%zmm10, %zmm5 {%k4} {z}
	vpcmpeqd	%ymm6, %ymm22, %k4
	vmovapd	%zmm10, %zmm4 {%k3} {z}
	vpcmpeqd	%ymm6, %ymm30, %k3
	vmulpd	%zmm5, %zmm11, %zmm8
	vmovapd	%zmm10, %zmm7 {%k4} {z}
	vmovapd	%zmm10, %zmm6 {%k3} {z}
	vmulpd	%zmm7, %zmm11, %zmm15
	vfmadd231pd	%zmm1, %zmm24, %zmm25   # zmm25 = (zmm24 * zmm1) + zmm25
	vfmadd231pd	%zmm4, %zmm24, %zmm8    # zmm8 = (zmm24 * zmm4) + zmm8
	vsubpd	%zmm4, %zmm5, %zmm4
	vpaddd	.LCPI6_14(%rip){1to8}, %ymm30, %ymm5
	vfmadd231pd	%zmm6, %zmm24, %zmm15   # zmm15 = (zmm24 * zmm6) + zmm15
	vpcmpeqd	%ymm2, %ymm22, %k4
	vpcmpeqd	%ymm2, %ymm30, %k3
	vmovapd	%zmm10, %zmm2 {%k4} {z}
	vmulpd	%zmm2, %zmm11, %zmm22
	vmovapd	%zmm10, %zmm14 {%k3} {z}
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm14, %zmm24, %zmm22  # zmm22 = (zmm24 * zmm14) + zmm22
	vfmsub231pd	%zmm24, %zmm23, %zmm24  # zmm24 = (zmm23 * zmm24) - zmm24
	vfmsub213pd	%zmm10, %zmm0, %zmm23   # zmm23 = (zmm0 * zmm23) - zmm10
	vxorpd	%xmm0, %xmm0, %xmm0
	vgatherdpd	(%rsi,%ymm30,8), %zmm0 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm24, %zmm31, %zmm24
	vmulpd	%zmm23, %zmm18, %zmm12
	vxorpd	%xmm31, %xmm31, %xmm31
	vmulpd	%zmm24, %zmm18, %zmm27
	vpaddd	.LCPI6_4(%rip){1to8}, %ymm30, %ymm18
	vpaddd	.LCPI6_5(%rip){1to8}, %ymm30, %ymm24
	vmulpd	%zmm0, %zmm12, %zmm23
	vfmadd231pd	%zmm0, %zmm27, %zmm16   # zmm16 = (zmm27 * zmm0) + zmm16
	vfmsub231pd	%zmm26, %zmm17, %zmm23  # zmm23 = (zmm17 * zmm26) - zmm23
	vxorpd	%xmm26, %xmm26, %xmm26
	vpmovzxdq	%ymm18, %zmm0           # zmm0 = ymm18[0],zero,ymm18[1],zero,ymm18[2],zero,ymm18[3],zero,ymm18[4],zero,ymm18[5],zero,ymm18[6],zero,ymm18[7],zero
	vpaddd	.LCPI6_9(%rip){1to8}, %ymm30, %ymm18
	vgatherqpd	(%rsi,%zmm0,8), %zmm31 {%k3}
	vpmovzxdq	%ymm24, %zmm0           # zmm0 = ymm24[0],zero,ymm24[1],zero,ymm24[2],zero,ymm24[3],zero,ymm24[4],zero,ymm24[5],zero,ymm24[6],zero,ymm24[7],zero
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rsi,%zmm0,8), %zmm26 {%k3}
	vsubpd	400(%rsp), %zmm29, %zmm0        # 64-byte Folded Reload
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm29, %xmm29, %xmm29
	vmulpd	%zmm31, %zmm12, %zmm24
	vfmadd231pd	%zmm31, %zmm27, %zmm19  # zmm19 = (zmm27 * zmm31) + zmm19
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm0, %zmm17, %zmm24   # zmm24 = (zmm17 * zmm0) - zmm24
	vpaddd	.LCPI6_6(%rip){1to8}, %ymm30, %ymm0
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rsi,%zmm0,8), %zmm31 {%k3}
	vpaddd	.LCPI6_7(%rip){1to8}, %ymm30, %ymm0
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm31, %zmm27, %zmm20  # zmm20 = (zmm27 * zmm31) + zmm20
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rsi,%zmm0,8), %zmm29 {%k3}
	vsubpd	%zmm28, %zmm9, %zmm0
	vmulpd	%zmm31, %zmm12, %zmm9
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm31, %xmm31, %xmm31
	vxorpd	%xmm28, %xmm28, %xmm28
	vfmsub231pd	%zmm0, %zmm17, %zmm9    # zmm9 = (zmm17 * zmm0) - zmm9
	vpaddd	.LCPI6_8(%rip){1to8}, %ymm30, %ymm0
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rsi,%zmm0,8), %zmm31 {%k3}
	vpmovzxdq	%ymm18, %zmm0           # zmm0 = ymm18[0],zero,ymm18[1],zero,ymm18[2],zero,ymm18[3],zero,ymm18[4],zero,ymm18[5],zero,ymm18[6],zero,ymm18[7],zero
	vpaddd	.LCPI6_10(%rip){1to8}, %ymm30, %ymm18
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rsi,%zmm0,8), %zmm28 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm31, %zmm12, %zmm0
	vfmadd231pd	%zmm31, %zmm27, %zmm21  # zmm21 = (zmm27 * zmm31) + zmm21
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm13, %zmm17, %zmm0   # zmm0 = (zmm17 * zmm13) - zmm0
	vpmovzxdq	%ymm18, %zmm13          # zmm13 = ymm18[0],zero,ymm18[1],zero,ymm18[2],zero,ymm18[3],zero,ymm18[4],zero,ymm18[5],zero,ymm18[6],zero,ymm18[7],zero
	vgatherqpd	(%rsi,%zmm13,8), %zmm31 {%k3}
	vpaddd	.LCPI6_11(%rip){1to8}, %ymm30, %ymm13
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm31, %zmm12, %zmm1
	vfmadd231pd	%zmm31, %zmm27, %zmm25  # zmm25 = (zmm27 * zmm31) + zmm25
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm3, %zmm17, %zmm1    # zmm1 = (zmm17 * zmm3) - zmm1
	vpaddd	.LCPI6_12(%rip){1to8}, %ymm30, %ymm3
	vpmovzxdq	%ymm13, %zmm18          # zmm18 = ymm13[0],zero,ymm13[1],zero,ymm13[2],zero,ymm13[3],zero,ymm13[4],zero,ymm13[5],zero,ymm13[6],zero,ymm13[7],zero
	vpxor	%xmm13, %xmm13, %xmm13
	vgatherqpd	(%rsi,%zmm18,8), %zmm13 {%k3}
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm18, %xmm18, %xmm18
	vpmovzxdq	%ymm3, %zmm3            # zmm3 = ymm3[0],zero,ymm3[1],zero,ymm3[2],zero,ymm3[3],zero,ymm3[4],zero,ymm3[5],zero,ymm3[6],zero,ymm3[7],zero
	vgatherqpd	(%rsi,%zmm3,8), %zmm18 {%k3}
	vpaddd	.LCPI6_13(%rip){1to8}, %ymm30, %ymm3
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm18, %zmm27, %zmm8   # zmm8 = (zmm27 * zmm18) + zmm8
	vpmovzxdq	%ymm3, %zmm3            # zmm3 = ymm3[0],zero,ymm3[1],zero,ymm3[2],zero,ymm3[3],zero,ymm3[4],zero,ymm3[5],zero,ymm3[6],zero,ymm3[7],zero
	vgatherqpd	(%rsi,%zmm3,8), %zmm31 {%k3}
	vmulpd	%zmm18, %zmm12, %zmm3
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm18, %xmm18, %xmm18
	vfmsub231pd	%zmm4, %zmm17, %zmm3    # zmm3 = (zmm17 * zmm4) - zmm3
	vpmovzxdq	%ymm5, %zmm4            # zmm4 = ymm5[0],zero,ymm5[1],zero,ymm5[2],zero,ymm5[3],zero,ymm5[4],zero,ymm5[5],zero,ymm5[6],zero,ymm5[7],zero
	vsubpd	%zmm6, %zmm7, %zmm5
	vpaddd	.LCPI6_16(%rip){1to8}, %ymm30, %ymm6
	vxorpd	%xmm7, %xmm7, %xmm7
	vgatherqpd	(%rsi,%zmm4,8), %zmm18 {%k3}
	kxnorw	%k0, %k0, %k3
	vpcmpneqd	.LCPI6_0(%rip){1to8}, %ymm30, %k0
	vmulpd	%zmm18, %zmm12, %zmm4
	vfmadd231pd	%zmm18, %zmm27, %zmm15  # zmm15 = (zmm27 * zmm18) + zmm15
	vmovupd	464(%rsp), %zmm18               # 64-byte Reload
	vfmsub231pd	%zmm5, %zmm17, %zmm4    # zmm4 = (zmm17 * zmm5) - zmm4
	vpmovzxdq	%ymm6, %zmm5            # zmm5 = ymm6[0],zero,ymm6[1],zero,ymm6[2],zero,ymm6[3],zero,ymm6[4],zero,ymm6[5],zero,ymm6[6],zero,ymm6[7],zero
	vmovupd	64(%rcx,%rbx,8), %zmm6
	vgatherqpd	(%rsi,%zmm5,8), %zmm7 {%k3}
	vsubpd	%zmm14, %zmm2, %zmm5
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm14, %xmm14, %xmm14
	vmulpd	%zmm7, %zmm12, %zmm2
	vfmadd231pd	%zmm7, %zmm27, %zmm22   # zmm22 = (zmm27 * zmm7) + zmm22
	vmulpd	%zmm11, %zmm11, %zmm7
	vxorpd	%xmm12, %xmm12, %xmm12
	vmovupd	208(%rsp), %zmm27               # 64-byte Reload
	vfmsub231pd	%zmm5, %zmm17, %zmm2    # zmm2 = (zmm17 * zmm5) - zmm2
	vpaddd	.LCPI6_15(%rip){1to8}, %ymm30, %ymm5
	vpaddd	.LCPI6_17(%rip){1to8}, %ymm30, %ymm30
	vfmsub231pd	%zmm11, %zmm7, %zmm11   # zmm11 = (zmm7 * zmm11) - zmm11
	vfmsub132pd	.LCPI6_3(%rip){1to8}, %zmm10, %zmm7 # zmm7 = (zmm7 * mem) - zmm10
	vmulpd	272(%rsp), %zmm11, %zmm11       # 64-byte Folded Reload
	vxorpd	%xmm17, %xmm17, %xmm17
	vpmovzxdq	%ymm5, %zmm5            # zmm5 = ymm5[0],zero,ymm5[1],zero,ymm5[2],zero,ymm5[3],zero,ymm5[4],zero,ymm5[5],zero,ymm5[6],zero,ymm5[7],zero
	vmulpd	%zmm11, %zmm27, %zmm11
	vmulpd	%zmm7, %zmm27, %zmm7
	vgatherqpd	(%rsi,%zmm5,8), %zmm12 {%k3}
	vpmovzxdq	%ymm30, %zmm5           # zmm5 = ymm30[0],zero,ymm30[1],zero,ymm30[2],zero,ymm30[3],zero,ymm30[4],zero,ymm30[5],zero,ymm30[6],zero,ymm30[7],zero
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm18, %zmm11, %zmm16  # zmm16 = (zmm11 * zmm18) + zmm16
	vfmadd231pd	%zmm13, %zmm11, %zmm25  # zmm25 = (zmm11 * zmm13) + zmm25
	vfmadd231pd	%zmm31, %zmm11, %zmm8   # zmm8 = (zmm11 * zmm31) + zmm8
	vfmadd231pd	%zmm26, %zmm11, %zmm19  # zmm19 = (zmm11 * zmm26) + zmm19
	vfmadd231pd	%zmm29, %zmm11, %zmm20  # zmm20 = (zmm11 * zmm29) + zmm20
	vfmadd231pd	%zmm28, %zmm11, %zmm21  # zmm21 = (zmm11 * zmm28) + zmm21
	vfmadd231pd	%zmm18, %zmm7, %zmm23   # zmm23 = (zmm7 * zmm18) + zmm23
	vfmadd231pd	%zmm26, %zmm7, %zmm24   # zmm24 = (zmm7 * zmm26) + zmm24
	vfmadd231pd	%zmm13, %zmm7, %zmm1    # zmm1 = (zmm7 * zmm13) + zmm1
	vfmadd231pd	%zmm29, %zmm7, %zmm9    # zmm9 = (zmm7 * zmm29) + zmm9
	vfmadd231pd	%zmm28, %zmm7, %zmm0    # zmm0 = (zmm7 * zmm28) + zmm0
	vfmadd231pd	%zmm31, %zmm7, %zmm3    # zmm3 = (zmm7 * zmm31) + zmm3
	vmovupd	64(%rbp,%rbx,8), %zmm18
	vmovupd	64(%r13,%rbx,8), %zmm13
	vmovupd	64(%r12,%rbx,8), %zmm26
	vgatherqpd	(%rsi,%zmm5,8), %zmm14 {%k3}
	vmovupd	64(%r8,%rbx,8), %zmm5
	vcmpneqpd	%zmm17, %zmm6, %k3
	vfmadd231pd	%zmm12, %zmm7, %zmm4    # zmm4 = (zmm7 * zmm12) + zmm4
	vfmadd231pd	%zmm12, %zmm11, %zmm15  # zmm15 = (zmm11 * zmm12) + zmm15
	vmovupd	64(%r15,%rbx,8), %zmm12
	vfmadd231pd	%zmm23, %zmm6, %zmm16   # zmm16 = (zmm6 * zmm23) + zmm16
	vfmadd231pd	%zmm1, %zmm6, %zmm25    # zmm25 = (zmm6 * zmm1) + zmm25
	vfmadd231pd	%zmm3, %zmm6, %zmm8     # zmm8 = (zmm6 * zmm3) + zmm8
	vfmadd231pd	%zmm24, %zmm6, %zmm19   # zmm19 = (zmm6 * zmm24) + zmm19
	vfmadd231pd	%zmm9, %zmm6, %zmm20    # zmm20 = (zmm6 * zmm9) + zmm20
	vfmadd231pd	%zmm0, %zmm6, %zmm21    # zmm21 = (zmm6 * zmm0) + zmm21
	vfmadd231pd	%zmm7, %zmm14, %zmm2    # zmm2 = (zmm14 * zmm7) + zmm2
	vmovupd	64(%r14,%rbx,8), %zmm7
	movq	648(%rsp), %r14
	vfmadd231pd	%zmm14, %zmm11, %zmm22  # zmm22 = (zmm11 * zmm14) + zmm22
	vfmadd231pd	%zmm4, %zmm6, %zmm15    # zmm15 = (zmm6 * zmm4) + zmm15
	vmulpd	%zmm9, %zmm13, %zmm9
	vmulpd	%zmm0, %zmm26, %zmm0
	vcmpneqpd	%zmm17, %zmm5, %k4
	vmovupd	64(%r11,%rbx,8), %zmm17
	vmulpd	%zmm1, %zmm12, %zmm1
	vmovapd	%zmm12, %zmm30 {%k5} {z}
	vfmadd231pd	%zmm6, %zmm2, %zmm22    # zmm22 = (zmm2 * zmm6) + zmm22
	vmulpd	%zmm9, %zmm5, %zmm9 {%k2} {z}
	vmulpd	%zmm0, %zmm5, %zmm0 {%k2} {z}
	korb	%k4, %k3, %k3
	kmovw	-114(%rsp), %k4                 # 2-byte Reload
	vmovupd	64(%r14,%rbx,8), %zmm11
	movq	656(%rsp), %r14
	korb	%k3, %k2, %k3
	korb	%k0, %k3, %k3
	vmulpd	%zmm1, %zmm5, %zmm1 {%k2} {z}
	vmovapd	%zmm7, %zmm29 {%k6} {z}
	vmulpd	%zmm3, %zmm7, %zmm3
	vmulpd	%zmm25, %zmm12, %zmm30 {%k3}
	vmulpd	%zmm8, %zmm7, %zmm29 {%k3}
	vmovupd	64(%r14,%rbx,8), %zmm27
	vmovapd	%zmm17, %zmm14 {%k4} {z}
	vmulpd	%zmm16, %zmm17, %zmm14 {%k3}
	vmulpd	%zmm23, %zmm17, %zmm17
	kmovw	-116(%rsp), %k4                 # 2-byte Reload
	vaddpd	64(%r10,%rbx,8), %zmm14, %zmm12
	vmulpd	%zmm3, %zmm5, %zmm3 {%k2} {z}
	vmovapd	%zmm11, %zmm28 {%k7} {z}
	vmulpd	%zmm4, %zmm11, %zmm4
	vmulpd	%zmm15, %zmm11, %zmm28 {%k3}
	vmulpd	%zmm17, %zmm5, %zmm7 {%k2} {z}
	vaddpd	64(%rax,%rbx,8), %zmm7, %zmm7
	vmovapd	%zmm18, %zmm16 {%k4} {z}
	kmovw	-118(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm19, %zmm18, %zmm16 {%k3}
	vmulpd	%zmm24, %zmm18, %zmm18
	vmulpd	%zmm4, %zmm5, %zmm4 {%k2} {z}
	vmulpd	%zmm2, %zmm27, %zmm2
	vmovapd	%zmm27, %zmm6 {%k1} {z}
	vmulpd	%zmm22, %zmm27, %zmm6 {%k3}
	vmulpd	%zmm18, %zmm5, %zmm11 {%k2} {z}
	vmovapd	%zmm13, %zmm19 {%k4} {z}
	kmovw	-120(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm20, %zmm13, %zmm19 {%k3}
	vmulpd	%zmm2, %zmm5, %zmm2 {%k2} {z}
	vaddpd	%zmm16, %zmm12, %zmm5
	vaddpd	%zmm11, %zmm7, %zmm7
	vaddpd	%zmm19, %zmm5, %zmm5
	vmovapd	%zmm26, %zmm20 {%k4} {z}
	vmulpd	%zmm21, %zmm26, %zmm20 {%k3}
	vaddpd	%zmm9, %zmm7, %zmm7
	vaddpd	%zmm20, %zmm5, %zmm5
	vaddpd	%zmm0, %zmm7, %zmm0
	vaddpd	%zmm30, %zmm5, %zmm5
	vaddpd	%zmm1, %zmm0, %zmm0
	vaddpd	%zmm29, %zmm5, %zmm1
	vaddpd	%zmm3, %zmm0, %zmm0
	vaddpd	%zmm28, %zmm1, %zmm1
	vaddpd	%zmm4, %zmm0, %zmm0
	vaddpd	%zmm6, %zmm1, %zmm1
	vaddpd	%zmm2, %zmm0, %zmm0
	vmovupd	%zmm1, 64(%r10,%rbx,8)
	vmovupd	%zmm0, 64(%rax,%rbx,8)
	addq	$8, %rbx
	cmpq	$56, %rbx
	jb	.LBB6_1
# %bb.2:
	addq	$536, %rsp                      # imm = 0x218
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end6:
	.size	vdw_accum_tile64_b8_add, .Lfunc_end6-vdw_accum_tile64_b8_add
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function vdw_accum_pot_b8_add_plane
.LCPI7_0:
	.long	18                              # 0x12
.LCPI7_4:
	.long	20                              # 0x14
.LCPI7_5:
	.long	21                              # 0x15
.LCPI7_6:
	.long	40                              # 0x28
.LCPI7_7:
	.long	41                              # 0x29
.LCPI7_8:
	.long	60                              # 0x3c
.LCPI7_9:
	.long	61                              # 0x3d
.LCPI7_10:
	.long	80                              # 0x50
.LCPI7_11:
	.long	81                              # 0x51
.LCPI7_12:
	.long	100                             # 0x64
.LCPI7_13:
	.long	101                             # 0x65
.LCPI7_14:
	.long	120                             # 0x78
.LCPI7_15:
	.long	121                             # 0x79
.LCPI7_16:
	.long	140                             # 0x8c
.LCPI7_17:
	.long	141                             # 0x8d
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI7_1:
	.quad	0x4018000000000000              # double 6
.LCPI7_2:
	.quad	0x3ff0000000000000              # double 1
.LCPI7_3:
	.quad	0x4008000000000000              # double 3
	.text
	.globl	vdw_accum_pot_b8_add_plane
	.p2align	4
	.type	vdw_accum_pot_b8_add_plane,@function
vdw_accum_pot_b8_add_plane:             # @vdw_accum_pot_b8_add_plane
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	subq	$600, %rsp                      # imm = 0x258
	movl	664(%rsp), %r10d
	movq	%rdi, %rbp
	movq	%r9, -80(%rsp)                  # 8-byte Spill
	movq	%rcx, %r12
	xorl	%ecx, %ecx
	movl	$255, %r9d
	movl	$0, %edi
	movq	%r8, -72(%rsp)                  # 8-byte Spill
	movl	$0, %ebx
	movl	$0, %r15d
	movq	%rbp, -56(%rsp)                 # 8-byte Spill
	leal	1(%r10), %eax
	cmpl	$19, %r10d
	leal	2(%r10), %r8d
	leal	3(%r10), %r11d
	leal	5(%r10), %r14d
	leal	6(%r10), %r13d
	cmovel	%r9d, %edi
	movl	%eax, 464(%rsp)                 # 4-byte Spill
	cmpl	$19, %eax
	movl	$0, %eax
	movl	%r8d, -48(%rsp)                 # 4-byte Spill
	movl	%r11d, 336(%rsp)                # 4-byte Spill
	movl	%r14d, -112(%rsp)               # 4-byte Spill
	movl	%r13d, -104(%rsp)               # 4-byte Spill
	cmovel	%r9d, %eax
	cmpl	$19, %r8d
	movl	$0, %r8d
	cmovel	%r9d, %r8d
	cmpl	$19, %r11d
	leal	4(%r10), %r11d
	cmovel	%r9d, %ebx
	cmpl	$19, %r11d
	cmovel	%r9d, %r15d
	cmpl	$19, %r14d
	movl	$0, %r14d
	cmovel	%r9d, %r14d
	cmpl	$19, %r13d
	movl	$0, %r13d
	cmovel	%r9d, %r13d
	movl	%r13d, 272(%rsp)                # 4-byte Spill
	leal	7(%r10), %r13d
	cmpl	$19, %r13d
	movl	%r13d, 400(%rsp)                # 4-byte Spill
	cmovel	%r9d, %ecx
	testq	%rbp, %rbp
	jle	.LBB7_5
# %bb.1:                                # %.lr.ph
	kmovd	%ebx, %k7
	movl	-104(%rsp), %ebx                # 4-byte Reload
	kmovd	%edi, %k1
	vpbroadcastd	%r11d, %ymm9
	movl	464(%rsp), %r9d                 # 4-byte Reload
	kmovd	%r8d, %k6
	movl	336(%rsp), %r8d                 # 4-byte Reload
	movq	712(%rsp), %rdi
	movl	-112(%rsp), %r11d               # 4-byte Reload
	vbroadcastsd	.LCPI7_1(%rip), %zmm11  # zmm11 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vbroadcastsd	.LCPI7_2(%rip), %zmm26  # zmm26 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vpbroadcastd	.LCPI7_0(%rip), %ymm3   # ymm3 = [18,18,18,18,18,18,18,18]
	kmovd	%r14d, %k2
	vpbroadcastd	%r10d, %ymm4
	movq	736(%rsp), %r10
	movq	704(%rsp), %r13
	movq	696(%rsp), %rbp
	movq	656(%rsp), %r14
	vpcmpeqd	%ymm8, %ymm8, %ymm8
	movq	$0, -88(%rsp)                   # 8-byte Folded Spill
	vxorpd	%xmm31, %xmm31, %xmm31
	kmovw	%k1, -114(%rsp)                 # 2-byte Spill
	kmovd	%eax, %k1
	movl	-48(%rsp), %eax                 # 4-byte Reload
	kmovw	%k2, -116(%rsp)                 # 2-byte Spill
	vmovdqu	%ymm4, 240(%rsp)                # 32-byte Spill
	vmovdqu	%ymm9, 112(%rsp)                # 32-byte Spill
	kmovw	%k1, -122(%rsp)                 # 2-byte Spill
	kmovd	%r15d, %k1
	movq	672(%rsp), %r15
	vpbroadcastd	%ebx, %ymm12
	movl	272(%rsp), %ebx                 # 4-byte Reload
	vpbroadcastd	%r9d, %ymm5
	vpbroadcastd	%r8d, %ymm7
	vpbroadcastd	%r11d, %ymm10
	movl	%ecx, %r8d
	movq	%rdi, -96(%rsp)                 # 8-byte Spill
	movq	728(%rsp), %rcx
	movq	720(%rsp), %r9
	movq	688(%rsp), %r11
	movq	680(%rsp), %rdi
	vpbroadcastd	%eax, %ymm6
	movq	744(%rsp), %rax
	vmovdqu	%ymm5, 208(%rsp)                # 32-byte Spill
	vmovdqu	%ymm7, 144(%rsp)                # 32-byte Spill
	vmovdqu	%ymm10, 80(%rsp)                # 32-byte Spill
	vmovdqu	%ymm12, 48(%rsp)                # 32-byte Spill
	vmovdqu	%ymm6, 176(%rsp)                # 32-byte Spill
	kmovd	%ebx, %k2
	movl	400(%rsp), %ebx                 # 4-byte Reload
	kmovw	%k2, -118(%rsp)                 # 2-byte Spill
	kmovd	%r8d, %k2
	kmovw	%k2, -120(%rsp)                 # 2-byte Spill
	vpbroadcastd	%ebx, %ymm28
	vmovdqu64	%ymm28, 16(%rsp)        # 32-byte Spill
	.p2align	4
.LBB7_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB7_3 Depth 2
	vbroadcastsd	152(%rsi), %zmm0
	movq	%r12, -64(%rsp)                 # 8-byte Spill
	movq	%rcx, -112(%rsp)                # 8-byte Spill
	movq	-80(%rsp), %rcx                 # 8-byte Reload
	movq	-96(%rsp), %r12                 # 8-byte Reload
	movq	%r9, -104(%rsp)                 # 8-byte Spill
	movq	$-8, %r9
	vmovups	%zmm0, 528(%rsp)                # 64-byte Spill
	.p2align	4
.LBB7_3:                                #   Parent Loop BB7_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vpaddd	32(%r14,%r9,4), %ymm8, %ymm1
	movq	-64(%rsp), %r8                  # 8-byte Reload
	vpxor	%xmm2, %xmm2, %xmm2
	kxnorw	%k0, %k0, %k2
	kmovq	%k7, %k5
	kmovq	%k6, %k7
	kmovw	-114(%rsp), %k6                 # 2-byte Reload
	movq	-104(%rsp), %rbx                # 8-byte Reload
	vpcmpltd	.LCPI7_0(%rip){1to8}, %ymm1, %k3
	vmovupd	64(%r8,%r9,8), %zmm0
	movq	-72(%rsp), %r8                  # 8-byte Reload
	vpmaxsd	%ymm2, %ymm1, %ymm2
	vpbroadcastd	.LCPI7_0(%rip), %ymm1   # ymm1 = [18,18,18,18,18,18,18,18]
	vpminsd	%ymm3, %ymm2, %ymm30
	vpxor	%xmm3, %xmm3, %xmm3
	vpsubd	%ymm8, %ymm30, %ymm2
	vgatherdpd	(%rsi,%ymm2,8), %zmm3 {%k2}
	vcmpunordpd	%zmm31, %zmm0, %k2
	vcmplepd	%zmm0, %zmm3, %k3 {%k3}
	vxorpd	%xmm3, %xmm3, %xmm3
	vmovdqa32	%ymm2, %ymm30 {%k3}
	vmovdqa32	%ymm1, %ymm30 {%k2}
	vpsubd	%ymm8, %ymm30, %ymm21
	kxnorw	%k0, %k0, %k2
	vxorpd	%xmm2, %xmm2, %xmm2
	kxnorw	%k0, %k0, %k3
	vpmovzxdq	%ymm21, %zmm1           # zmm1 = ymm21[0],zero,ymm21[1],zero,ymm21[2],zero,ymm21[3],zero,ymm21[4],zero,ymm21[5],zero,ymm21[6],zero,ymm21[7],zero
	vgatherdpd	(%rsi,%ymm30,8), %zmm2 {%k2}
	kxnorw	%k0, %k0, %k2
	vpcmpeqd	%ymm4, %ymm21, %k4
	vgatherqpd	(%rsi,%zmm1,8), %zmm3 {%k2}
	vcmpneqpd	528(%rsp), %zmm0, %k2   # 64-byte Folded Reload
	vsubpd	%zmm2, %zmm3, %zmm8
	vsubpd	%zmm0, %zmm3, %zmm3
	vsubpd	%zmm2, %zmm0, %zmm2
	vxorpd	%xmm0, %xmm0, %xmm0
	vdivpd	%zmm11, %zmm8, %zmm31
	vdivpd	%zmm8, %zmm3, %zmm23
	vdivpd	%zmm8, %zmm2, %zmm11
	vmovupd	%zmm8, -48(%rsp)                # 64-byte Spill
	vdivpd	%zmm8, %zmm26, %zmm16
	vmovapd	%zmm26, %zmm8
	vgatherqpd	(%rdx,%zmm1,8), %zmm0 {%k3}
	vpcmpeqd	%ymm4, %ymm30, %k3
	vmovapd	%zmm26, %zmm25 {%k3} {z}
	vmovapd	%zmm26, %zmm26 {%k4} {z}
	vpcmpeqd	%ymm5, %ymm21, %k4
	vpcmpeqd	%ymm5, %ymm30, %k3
	vmovapd	%zmm8, %zmm27 {%k4} {z}
	vpcmpeqd	%ymm6, %ymm21, %k4
	vmovapd	%zmm8, %zmm17 {%k4} {z}
	vpcmpeqd	%ymm7, %ymm21, %k4
	vmovapd	%zmm8, %zmm1 {%k4} {z}
	vpcmpeqd	%ymm9, %ymm21, %k4
	vmovupd	%zmm0, 464(%rsp)                # 64-byte Spill
	vmovapd	%zmm8, %zmm0 {%k3} {z}
	vpcmpeqd	%ymm6, %ymm30, %k3
	vmovapd	%zmm8, %zmm3 {%k4} {z}
	vpcmpeqd	%ymm10, %ymm21, %k4
	vmovupd	%zmm0, 400(%rsp)                # 64-byte Spill
	vmovapd	%zmm8, %zmm29 {%k3} {z}
	vpcmpeqd	%ymm7, %ymm30, %k3
	vmovapd	%zmm8, %zmm4 {%k4} {z}
	vpcmpeqd	%ymm12, %ymm21, %k4
	vmovapd	%zmm8, %zmm7 {%k3} {z}
	vpcmpeqd	%ymm9, %ymm30, %k3
	vmovapd	%zmm8, %zmm5 {%k4} {z}
	vpcmpeqd	%ymm28, %ymm21, %k4
	vmovapd	%zmm8, %zmm2 {%k3} {z}
	vpcmpeqd	%ymm10, %ymm30, %k3
	vmovapd	%zmm8, %zmm9 {%k3} {z}
	vpcmpeqd	%ymm12, %ymm30, %k3
	vmovapd	%zmm8, %zmm12 {%k4} {z}
	vmovapd	%zmm8, %zmm6 {%k3} {z}
	vpcmpeqd	%ymm28, %ymm30, %k3
	vpxord	%xmm28, %xmm28, %xmm28
	vmovapd	%zmm8, %zmm10 {%k3} {z}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm27, %zmm11, %zmm18
	vmulpd	%zmm1, %zmm11, %zmm20
	vmulpd	%zmm4, %zmm11, %zmm14
	vmulpd	%zmm26, %zmm11, %zmm15
	vmulpd	%zmm17, %zmm11, %zmm19
	vmulpd	%zmm3, %zmm11, %zmm24
	vmulpd	%zmm5, %zmm11, %zmm13
	vmulpd	%zmm12, %zmm11, %zmm21
	vmulpd	%zmm23, %zmm23, %zmm22
	vmovupd	%zmm31, 272(%rsp)               # 64-byte Spill
	vsubpd	400(%rsp), %zmm27, %zmm27       # 64-byte Folded Reload
	vsubpd	%zmm7, %zmm1, %zmm1
	vsubpd	%zmm9, %zmm4, %zmm4
	vgatherdpd	(%rdx,%ymm30,8), %zmm28 {%k3}
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm25, %zmm23, %zmm15  # zmm15 = (zmm23 * zmm25) + zmm15
	vfmadd231pd	%zmm0, %zmm23, %zmm18   # zmm18 = (zmm23 * zmm0) + zmm18
	vfmadd231pd	%zmm2, %zmm23, %zmm24   # zmm24 = (zmm23 * zmm2) + zmm24
	vfmadd231pd	%zmm9, %zmm23, %zmm14   # zmm14 = (zmm23 * zmm9) + zmm14
	vfmadd231pd	%zmm29, %zmm23, %zmm19  # zmm19 = (zmm23 * zmm29) + zmm19
	vfmadd231pd	%zmm7, %zmm23, %zmm20   # zmm20 = (zmm23 * zmm7) + zmm20
	vfmadd231pd	%zmm6, %zmm23, %zmm13   # zmm13 = (zmm23 * zmm6) + zmm13
	vfmadd231pd	%zmm10, %zmm23, %zmm21  # zmm21 = (zmm23 * zmm10) + zmm21
	vfmsub231pd	%zmm23, %zmm22, %zmm23  # zmm23 = (zmm22 * zmm23) - zmm23
	vfmsub132pd	.LCPI7_3(%rip){1to8}, %zmm8, %zmm22 # zmm22 = (zmm22 * mem) - zmm8
	vmovapd	%zmm31, %zmm0
	vsubpd	%zmm25, %zmm26, %zmm25
	vmulpd	-48(%rsp), %zmm23, %zmm23       # 64-byte Folded Reload
	vsubpd	%zmm2, %zmm3, %zmm2
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm9, %xmm9, %xmm9
	vmulpd	%zmm23, %zmm0, %zmm26
	vpaddd	.LCPI7_5(%rip){1to8}, %ymm30, %ymm0
	vmulpd	%zmm22, %zmm31, %zmm31
	vfmadd231pd	%zmm28, %zmm26, %zmm15  # zmm15 = (zmm26 * zmm28) + zmm15
	vmulpd	%zmm28, %zmm31, %zmm22
	vxorpd	%xmm28, %xmm28, %xmm28
	vfmsub231pd	%zmm25, %zmm16, %zmm22  # zmm22 = (zmm16 * zmm25) - zmm22
	vxorpd	%xmm25, %xmm25, %xmm25
	vmovupd	%zmm22, 336(%rsp)               # 64-byte Spill
	vpaddd	.LCPI7_4(%rip){1to8}, %ymm30, %ymm22
	vpmovzxdq	%ymm22, %zmm23          # zmm23 = ymm22[0],zero,ymm22[1],zero,ymm22[2],zero,ymm22[3],zero,ymm22[4],zero,ymm22[5],zero,ymm22[6],zero,ymm22[7],zero
	vgatherqpd	(%rdx,%zmm23,8), %zmm28 {%k3}
	vpmovzxdq	%ymm0, %zmm23           # zmm23 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vpaddd	.LCPI7_6(%rip){1to8}, %ymm30, %ymm0
	kxnorw	%k0, %k0, %k3
	vgatherqpd	(%rdx,%zmm23,8), %zmm25 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm28, %zmm31, %zmm23
	vfmadd231pd	%zmm28, %zmm26, %zmm18  # zmm18 = (zmm26 * zmm28) + zmm18
	vxorpd	%xmm28, %xmm28, %xmm28
	vfmsub231pd	%zmm27, %zmm16, %zmm23  # zmm23 = (zmm16 * zmm27) - zmm23
	vpmovzxdq	%ymm0, %zmm27           # zmm27 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rdx,%zmm27,8), %zmm28 {%k3}
	vpaddd	.LCPI7_7(%rip){1to8}, %ymm30, %ymm27
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm28, %zmm31, %zmm22
	vfmadd231pd	%zmm28, %zmm26, %zmm19  # zmm19 = (zmm26 * zmm28) + zmm19
	vxorpd	%xmm28, %xmm28, %xmm28
	vpmovzxdq	%ymm27, %zmm0           # zmm0 = ymm27[0],zero,ymm27[1],zero,ymm27[2],zero,ymm27[3],zero,ymm27[4],zero,ymm27[5],zero,ymm27[6],zero,ymm27[7],zero
	vpxord	%xmm27, %xmm27, %xmm27
	vgatherqpd	(%rdx,%zmm0,8), %zmm27 {%k3}
	vsubpd	%zmm29, %zmm17, %zmm0
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm29, %xmm29, %xmm29
	vxorpd	%xmm17, %xmm17, %xmm17
	vfmsub231pd	%zmm0, %zmm16, %zmm22   # zmm22 = (zmm16 * zmm0) - zmm22
	vpaddd	.LCPI7_8(%rip){1to8}, %ymm30, %ymm0
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rdx,%zmm0,8), %zmm28 {%k3}
	vpaddd	.LCPI7_9(%rip){1to8}, %ymm30, %ymm0
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm28, %zmm31, %zmm7
	vfmadd231pd	%zmm28, %zmm26, %zmm20  # zmm20 = (zmm26 * zmm28) + zmm20
	vxorpd	%xmm28, %xmm28, %xmm28
	vfmsub231pd	%zmm1, %zmm16, %zmm7    # zmm7 = (zmm16 * zmm1) - zmm7
	vpaddd	.LCPI7_10(%rip){1to8}, %ymm30, %ymm1
	vpmovzxdq	%ymm0, %zmm0            # zmm0 = ymm0[0],zero,ymm0[1],zero,ymm0[2],zero,ymm0[3],zero,ymm0[4],zero,ymm0[5],zero,ymm0[6],zero,ymm0[7],zero
	vgatherqpd	(%rdx,%zmm0,8), %zmm29 {%k3}
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm0, %xmm0, %xmm0
	vpmovzxdq	%ymm1, %zmm1            # zmm1 = ymm1[0],zero,ymm1[1],zero,ymm1[2],zero,ymm1[3],zero,ymm1[4],zero,ymm1[5],zero,ymm1[6],zero,ymm1[7],zero
	vgatherqpd	(%rdx,%zmm1,8), %zmm17 {%k3}
	vpaddd	.LCPI7_11(%rip){1to8}, %ymm30, %ymm1
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm17, %zmm26, %zmm24  # zmm24 = (zmm26 * zmm17) + zmm24
	vpmovzxdq	%ymm1, %zmm1            # zmm1 = ymm1[0],zero,ymm1[1],zero,ymm1[2],zero,ymm1[3],zero,ymm1[4],zero,ymm1[5],zero,ymm1[6],zero,ymm1[7],zero
	vgatherqpd	(%rdx,%zmm1,8), %zmm28 {%k3}
	vmulpd	%zmm17, %zmm31, %zmm1
	kxnorw	%k0, %k0, %k3
	vxorpd	%xmm17, %xmm17, %xmm17
	vfmsub231pd	%zmm2, %zmm16, %zmm1    # zmm1 = (zmm16 * zmm2) - zmm1
	vpaddd	.LCPI7_12(%rip){1to8}, %ymm30, %ymm2
	vpmovzxdq	%ymm2, %zmm2            # zmm2 = ymm2[0],zero,ymm2[1],zero,ymm2[2],zero,ymm2[3],zero,ymm2[4],zero,ymm2[5],zero,ymm2[6],zero,ymm2[7],zero
	vgatherqpd	(%rdx,%zmm2,8), %zmm3 {%k3}
	vpaddd	.LCPI7_13(%rip){1to8}, %ymm30, %ymm2
	kxnorw	%k0, %k0, %k3
	vfmadd231pd	%zmm3, %zmm26, %zmm14   # zmm14 = (zmm26 * zmm3) + zmm14
	vpmovzxdq	%ymm2, %zmm2            # zmm2 = ymm2[0],zero,ymm2[1],zero,ymm2[2],zero,ymm2[3],zero,ymm2[4],zero,ymm2[5],zero,ymm2[6],zero,ymm2[7],zero
	vgatherqpd	(%rdx,%zmm2,8), %zmm17 {%k3}
	vmulpd	%zmm3, %zmm31, %zmm2
	kxnorw	%k0, %k0, %k3
	vfmsub231pd	%zmm4, %zmm16, %zmm2    # zmm2 = (zmm16 * zmm4) - zmm2
	vpaddd	.LCPI7_14(%rip){1to8}, %ymm30, %ymm4
	vpmovzxdq	%ymm4, %zmm3            # zmm3 = ymm4[0],zero,ymm4[1],zero,ymm4[2],zero,ymm4[3],zero,ymm4[4],zero,ymm4[5],zero,ymm4[6],zero,ymm4[7],zero
	vsubpd	%zmm6, %zmm5, %zmm4
	vpaddd	.LCPI7_16(%rip){1to8}, %ymm30, %ymm5
	vmovupd	64(%r8,%r9,8), %zmm6
	movq	-112(%rsp), %r8                 # 8-byte Reload
	vgatherqpd	(%rdx,%zmm3,8), %zmm0 {%k3}
	kxnorw	%k0, %k0, %k3
	vpcmpneqd	.LCPI7_0(%rip){1to8}, %ymm30, %k0
	vmulpd	%zmm0, %zmm31, %zmm3
	vfmadd231pd	%zmm0, %zmm26, %zmm13   # zmm13 = (zmm26 * zmm0) + zmm13
	vmulpd	%zmm11, %zmm11, %zmm0
	vfmsub231pd	%zmm4, %zmm16, %zmm3    # zmm3 = (zmm16 * zmm4) - zmm3
	vpmovzxdq	%ymm5, %zmm4            # zmm4 = ymm5[0],zero,ymm5[1],zero,ymm5[2],zero,ymm5[3],zero,ymm5[4],zero,ymm5[5],zero,ymm5[6],zero,ymm5[7],zero
	vsubpd	%zmm10, %zmm12, %zmm5
	vfmsub231pd	%zmm11, %zmm0, %zmm11   # zmm11 = (zmm0 * zmm11) - zmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm12, %xmm12, %xmm12
	vgatherqpd	(%rdx,%zmm4,8), %zmm9 {%k3}
	kxnorw	%k0, %k0, %k3
	vmulpd	%zmm9, %zmm31, %zmm4
	vfmadd231pd	%zmm9, %zmm26, %zmm21   # zmm21 = (zmm26 * zmm9) + zmm21
	vmulpd	-48(%rsp), %zmm11, %zmm9        # 64-byte Folded Reload
	vmovapd	%zmm8, %zmm26
	vmovupd	272(%rsp), %zmm8                # 64-byte Reload
	vmovupd	64(%r15,%r9,8), %zmm11
	vxorpd	%xmm31, %xmm31, %xmm31
	vfmsub231pd	%zmm5, %zmm16, %zmm4    # zmm4 = (zmm16 * zmm5) - zmm4
	vpaddd	.LCPI7_15(%rip){1to8}, %ymm30, %ymm16
	vpaddd	.LCPI7_17(%rip){1to8}, %ymm30, %ymm30
	vmulpd	%zmm9, %zmm8, %zmm9
	vpmovzxdq	%ymm16, %zmm5           # zmm5 = ymm16[0],zero,ymm16[1],zero,ymm16[2],zero,ymm16[3],zero,ymm16[4],zero,ymm16[5],zero,ymm16[6],zero,ymm16[7],zero
	vbroadcastsd	.LCPI7_3(%rip), %zmm16  # zmm16 = [3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0,3.0E+0]
	vfmadd231pd	%zmm25, %zmm9, %zmm18   # zmm18 = (zmm9 * zmm25) + zmm18
	vfmadd231pd	%zmm27, %zmm9, %zmm19   # zmm19 = (zmm9 * zmm27) + zmm19
	vfmadd231pd	%zmm29, %zmm9, %zmm20   # zmm20 = (zmm9 * zmm29) + zmm20
	vfmadd231pd	%zmm28, %zmm9, %zmm24   # zmm24 = (zmm9 * zmm28) + zmm24
	vfmadd231pd	%zmm17, %zmm9, %zmm14   # zmm14 = (zmm9 * zmm17) + zmm14
	vgatherqpd	(%rdx,%zmm5,8), %zmm10 {%k3}
	vpmovzxdq	%ymm30, %zmm5           # zmm5 = ymm30[0],zero,ymm30[1],zero,ymm30[2],zero,ymm30[3],zero,ymm30[4],zero,ymm30[5],zero,ymm30[6],zero,ymm30[7],zero
	kxnorw	%k0, %k0, %k3
	vmovupd	336(%rsp), %zmm30               # 64-byte Reload
	vgatherqpd	(%rdx,%zmm5,8), %zmm12 {%k3}
	vmovupd	64(%rcx,%r9,8), %zmm5
	vcmpneqpd	%zmm31, %zmm6, %k3
	vfmsub213pd	%zmm26, %zmm16, %zmm0   # zmm0 = (zmm16 * zmm0) - zmm26
	vmovupd	64(%rdi,%r9,8), %zmm16
	vfmadd231pd	%zmm10, %zmm9, %zmm13   # zmm13 = (zmm9 * zmm10) + zmm13
	vmulpd	%zmm0, %zmm8, %zmm0
	vmovupd	464(%rsp), %zmm8                # 64-byte Reload
	vfmadd231pd	%zmm12, %zmm9, %zmm21   # zmm21 = (zmm9 * zmm12) + zmm21
	vcmpneqpd	%zmm31, %zmm5, %k4
	vfmadd231pd	%zmm25, %zmm0, %zmm23   # zmm23 = (zmm0 * zmm25) + zmm23
	vfmadd231pd	%zmm27, %zmm0, %zmm22   # zmm22 = (zmm0 * zmm27) + zmm22
	vfmadd231pd	%zmm28, %zmm0, %zmm1    # zmm1 = (zmm0 * zmm28) + zmm1
	vfmadd231pd	%zmm17, %zmm0, %zmm2    # zmm2 = (zmm0 * zmm17) + zmm2
	vfmadd231pd	%zmm10, %zmm0, %zmm3    # zmm3 = (zmm0 * zmm10) + zmm3
	vfmadd231pd	%zmm0, %zmm12, %zmm4    # zmm4 = (zmm12 * zmm0) + zmm4
	vfmadd231pd	%zmm29, %zmm0, %zmm7    # zmm7 = (zmm0 * zmm29) + zmm7
	vmovupd	64(%r11,%r9,8), %zmm25
	vmovupd	64(%rbp,%r9,8), %zmm17
	vmovupd	64(%r13,%r9,8), %zmm10
	vmovapd	%zmm11, %zmm12 {%k6} {z}
	vmovupd	64(%r8,%r9,8), %zmm27
	vmovdqu64	16(%rsp), %ymm28        # 32-byte Reload
	kmovq	%k7, %k6
	korb	%k4, %k3, %k3
	kmovw	-122(%rsp), %k4                 # 2-byte Reload
	korb	%k3, %k2, %k3
	korb	%k0, %k3, %k3
	vfmadd231pd	%zmm7, %zmm6, %zmm20    # zmm20 = (zmm6 * zmm7) + zmm20
	vfmadd231pd	%zmm1, %zmm6, %zmm24    # zmm24 = (zmm6 * zmm1) + zmm24
	vfmadd231pd	%zmm23, %zmm6, %zmm18   # zmm18 = (zmm6 * zmm23) + zmm18
	vfmadd231pd	%zmm22, %zmm6, %zmm19   # zmm19 = (zmm6 * zmm22) + zmm19
	vfmadd231pd	%zmm2, %zmm6, %zmm14    # zmm14 = (zmm6 * zmm2) + zmm14
	vfmadd231pd	%zmm3, %zmm6, %zmm13    # zmm13 = (zmm6 * zmm3) + zmm13
	vfmadd231pd	%zmm6, %zmm4, %zmm21    # zmm21 = (zmm4 * zmm6) + zmm21
	vfmadd231pd	%zmm8, %zmm0, %zmm30    # zmm30 = (zmm0 * zmm8) + zmm30
	vfmadd231pd	%zmm8, %zmm9, %zmm15    # zmm15 = (zmm9 * zmm8) + zmm15
	vmovupd	64(%r12,%r9,8), %zmm0
	vmovupd	64(%rbx,%r9,8), %zmm9
	vmulpd	%zmm22, %zmm25, %zmm8
	vmulpd	%zmm7, %zmm17, %zmm7
	vmulpd	%zmm1, %zmm10, %zmm1
	vfmadd231pd	%zmm30, %zmm6, %zmm15   # zmm15 = (zmm6 * zmm30) + zmm15
	vmulpd	%zmm8, %zmm5, %zmm8 {%k2} {z}
	vmulpd	%zmm7, %zmm5, %zmm7 {%k2} {z}
	vmulpd	%zmm1, %zmm5, %zmm1 {%k2} {z}
	vmulpd	%zmm15, %zmm11, %zmm12 {%k3}
	vmovapd	%zmm16, %zmm15 {%k4} {z}
	kmovw	-116(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm18, %zmm16, %zmm15 {%k3}
	vmovapd	%zmm25, %zmm18 {%k7} {z}
	vmulpd	%zmm19, %zmm25, %zmm18 {%k3}
	vmovapd	%zmm17, %zmm19 {%k5} {z}
	vmulpd	%zmm20, %zmm17, %zmm19 {%k3}
	vmovapd	%zmm10, %zmm20 {%k1} {z}
	vmulpd	%zmm24, %zmm10, %zmm20 {%k3}
	vmulpd	%zmm30, %zmm11, %zmm11
	vmulpd	%zmm23, %zmm16, %zmm16
	vmovdqu	80(%rsp), %ymm10                # 32-byte Reload
	kmovq	%k5, %k7
	vmovapd	%zmm0, %zmm24 {%k4} {z}
	kmovw	-118(%rsp), %k4                 # 2-byte Reload
	vmulpd	%zmm14, %zmm0, %zmm24 {%k3}
	vmulpd	%zmm2, %zmm0, %zmm0
	vmulpd	%zmm3, %zmm9, %zmm2
	vmulpd	%zmm4, %zmm27, %zmm3
	vmulpd	%zmm11, %zmm5, %zmm4 {%k2} {z}
	vaddpd	64(%rax,%r9,8), %zmm4, %zmm4
	vbroadcastsd	.LCPI7_1(%rip), %zmm11  # zmm11 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vmulpd	%zmm0, %zmm5, %zmm0 {%k2} {z}
	vmulpd	%zmm2, %zmm5, %zmm2 {%k2} {z}
	vmulpd	%zmm3, %zmm5, %zmm3 {%k2} {z}
	vmovapd	%zmm9, %zmm14 {%k4} {z}
	vmulpd	%zmm13, %zmm9, %zmm14 {%k3}
	vaddpd	64(%r10,%r9,8), %zmm12, %zmm13
	vmulpd	%zmm16, %zmm5, %zmm9 {%k2} {z}
	kmovw	-120(%rsp), %k4                 # 2-byte Reload
	vmovdqu	48(%rsp), %ymm12                # 32-byte Reload
	vaddpd	%zmm9, %zmm4, %zmm4
	vmovapd	%zmm27, %zmm6 {%k4} {z}
	vmulpd	%zmm21, %zmm27, %zmm6 {%k3}
	vmovdqu	112(%rsp), %ymm9                # 32-byte Reload
	vaddpd	%zmm8, %zmm4, %zmm4
	vpcmpeqd	%ymm8, %ymm8, %ymm8
	vaddpd	%zmm15, %zmm13, %zmm5
	vaddpd	%zmm7, %zmm4, %zmm4
	vmovdqu	144(%rsp), %ymm7                # 32-byte Reload
	vaddpd	%zmm18, %zmm5, %zmm5
	vaddpd	%zmm1, %zmm4, %zmm1
	vaddpd	%zmm19, %zmm5, %zmm5
	vaddpd	%zmm0, %zmm1, %zmm0
	vaddpd	%zmm20, %zmm5, %zmm5
	vaddpd	%zmm2, %zmm0, %zmm0
	vaddpd	%zmm24, %zmm5, %zmm4
	vmovdqu	208(%rsp), %ymm5                # 32-byte Reload
	vaddpd	%zmm3, %zmm0, %zmm0
	vpbroadcastd	.LCPI7_0(%rip), %ymm3   # ymm3 = [18,18,18,18,18,18,18,18]
	vaddpd	%zmm14, %zmm4, %zmm1
	vmovdqu	240(%rsp), %ymm4                # 32-byte Reload
	vaddpd	%zmm6, %zmm1, %zmm1
	vmovdqu	176(%rsp), %ymm6                # 32-byte Reload
	vmovupd	%zmm1, 64(%r10,%r9,8)
	vmovupd	%zmm0, 64(%rax,%r9,8)
	addq	$8, %r9
	cmpq	$56, %r9
	jb	.LBB7_3
# %bb.4:                                #   in Loop: Header=BB7_2 Depth=1
	addq	$512, %r12                      # imm = 0x200
	movq	-88(%rsp), %r9                  # 8-byte Reload
	movq	-112(%rsp), %r8                 # 8-byte Reload
	movq	-104(%rsp), %rbx                # 8-byte Reload
	addq	$512, -72(%rsp)                 # 8-byte Folded Spill
                                        # imm = 0x200
	addq	$512, %rcx                      # imm = 0x200
	addq	$512, %rax                      # imm = 0x200
	addq	$512, %r10                      # imm = 0x200
	addq	$512, %r13                      # imm = 0x200
	addq	$512, %rbp                      # imm = 0x200
	addq	$512, %r11                      # imm = 0x200
	addq	$512, %rdi                      # imm = 0x200
	addq	$512, %r15                      # imm = 0x200
	addq	$256, %r14                      # imm = 0x100
	movq	%r12, -96(%rsp)                 # 8-byte Spill
	movq	-64(%rsp), %r12                 # 8-byte Reload
	movq	%rcx, -80(%rsp)                 # 8-byte Spill
	addq	$64, %r9
	addq	$512, %r8                       # imm = 0x200
	addq	$512, %rbx                      # imm = 0x200
	addq	$512, %r12                      # imm = 0x200
	movq	%r8, %rcx
	movq	%r9, -88(%rsp)                  # 8-byte Spill
	cmpq	-56(%rsp), %r9                  # 8-byte Folded Reload
	movq	%rbx, %r9
	jl	.LBB7_2
.LBB7_5:                                # %._crit_edge
	addq	$600, %rsp                      # imm = 0x258
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end7:
	.size	vdw_accum_pot_b8_add_plane, .Lfunc_end7-vdw_accum_pot_b8_add_plane
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
