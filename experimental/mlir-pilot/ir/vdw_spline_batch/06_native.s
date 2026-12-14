	.file	"LLVMDialectModule"
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0                          # -- Begin function vdw_spline_tile64_b4
.LCPI0_0:
	.quad	0x3ff0000000000000              # double 1
.LCPI0_2:
	.quad	0x4018000000000000              # double 6
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI0_1:
	.long	18                              # 0x12
.LCPI0_3:
	.long	17                              # 0x11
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
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI0_10:
	.zero	32
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
.LCPI0_11:
	.zero	64
	.text
	.globl	vdw_spline_tile64_b4
	.p2align	4
	.type	vdw_spline_tile64_b4,@function
vdw_spline_tile64_b4:                   # @vdw_spline_tile64_b4
# %bb.0:
	pushq	%rbx
	vmovsd	.LCPI0_0(%rip), %xmm4           # xmm4 = [1.0E+0,0.0E+0]
                                        # kill: def $r9d killed $r9d def $r9
	leal	1(%r9), %r10d
	cmpl	$19, %r9d
	leal	2(%r9), %r11d
	vbroadcastsd	152(%rdi), %zmm3
	vbroadcastsd	.LCPI0_0(%rip), %zmm15  # zmm15 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	leal	3(%r9), %ebx
	vpbroadcastd	.LCPI0_6(%rip), %ymm18  # ymm18 = [40,40,40,40,40,40,40,40]
	vpbroadcastd	.LCPI0_7(%rip), %ymm19  # ymm19 = [41,41,41,41,41,41,41,41]
	vpbroadcastd	.LCPI0_8(%rip), %ymm20  # ymm20 = [60,60,60,60,60,60,60,60]
	vpbroadcastd	.LCPI0_9(%rip), %ymm21  # ymm21 = [61,61,61,61,61,61,61,61]
	vpcmpeqd	%ymm9, %ymm9, %ymm9
	sete	%al
	cmpl	$19, %r10d
	vpbroadcastd	%r10d, %ymm1
	movq	24(%rsp), %r10
	vpbroadcastd	%r11d, %ymm2
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %r11d
	movq	16(%rsp), %r11
	vmovsd	%xmm4, %xmm4, %xmm5 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %ebx
	vmovsd	%xmm4, %xmm4, %xmm6 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	vmovsd	%xmm4, %xmm4, %xmm7 {%k1} {z}
	kmovd	%eax, %k1
	vpbroadcastd	%r9d, %ymm0
	movq	40(%rsp), %rax
	movq	32(%rsp), %r9
	vmovsd	%xmm4, %xmm4, %xmm8 {%k1} {z}
	vbroadcastsd	%xmm5, %zmm4
	vbroadcastsd	%xmm6, %zmm5
	vbroadcastsd	%xmm7, %zmm6
	vpbroadcastd	%ebx, %ymm7
	movq	$-8, %rbx
	vbroadcastsd	%xmm8, %zmm8
	.p2align	4
.LBB0_1:                                # =>This Inner Loop Header: Depth=1
	vpaddd	32(%r8,%rbx,4), %ymm9, %ymm23
	vmovupd	64(%rdx,%rbx,8), %zmm22
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm25, %xmm25, %xmm25
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm16, %xmm16, %xmm16
	vpmaxsd	.LCPI0_10(%rip), %ymm23, %ymm10
	vpminsd	.LCPI0_1(%rip){1to8}, %ymm10, %ymm24
	vpaddd	.LCPI0_5(%rip){1to8}, %ymm24, %ymm14
	vpxor	%xmm10, %xmm10, %xmm10
	vgatherdpd	(%rdi,%ymm24,8), %zmm10 {%k1}
	vpsubd	%ymm9, %ymm24, %ymm26
	kxnorw	%k0, %k0, %k1
	vpaddd	%ymm19, %ymm24, %ymm17
	vgatherdpd	(%rdi,%ymm26,8), %zmm25 {%k1}
	kxnorw	%k0, %k0, %k1
	vpcmpeqd	%ymm0, %ymm26, %k2
	vgatherdpd	(%rsi,%ymm24,8), %zmm11 {%k1}
	kxnorw	%k0, %k0, %k1
	vsubpd	%zmm10, %zmm25, %zmm28
	vsubpd	%zmm22, %zmm25, %zmm25
	vsubpd	%zmm10, %zmm22, %zmm10
	vmulpd	%zmm28, %zmm28, %zmm27
	vdivpd	.LCPI0_2(%rip){1to8}, %zmm27, %zmm30
	vdivpd	%zmm28, %zmm25, %zmm27
	vdivpd	%zmm28, %zmm10, %zmm29
	vmulpd	%zmm27, %zmm27, %zmm10
	vfmsub132pd	%zmm27, %zmm27, %zmm10  # zmm10 = (zmm10 * zmm27) - zmm27
	vmulpd	%zmm10, %zmm30, %zmm25
	vmulpd	%zmm29, %zmm29, %zmm10
	vfmsub132pd	%zmm29, %zmm29, %zmm10  # zmm10 = (zmm10 * zmm29) - zmm29
	vmulpd	%zmm10, %zmm30, %zmm28
	vxorpd	%xmm10, %xmm10, %xmm10
	vgatherdpd	(%rsi,%ymm26,8), %zmm10 {%k1}
	vmulpd	.LCPI0_11(%rip), %zmm29, %zmm30
	vpcmpeqd	%ymm0, %ymm24, %k1
	vmovapd	%zmm15, %zmm12 {%k1} {z}
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm28, %zmm10, %zmm10
	vfmadd231pd	%zmm11, %zmm25, %zmm10  # zmm10 = (zmm25 * zmm11) + zmm10
	vpaddd	.LCPI0_4(%rip){1to8}, %ymm24, %ymm11
	vblendmpd	%zmm29, %zmm30, %zmm31 {%k2}
	vpcmpeqd	%ymm1, %ymm26, %k2
	vfmadd231pd	%zmm12, %zmm27, %zmm31  # zmm31 = (zmm27 * zmm12) + zmm31
	vaddpd	%zmm10, %zmm31, %zmm10
	vgatherdpd	(%rsi,%ymm11,8), %zmm13 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm11, %xmm11, %xmm11
	vgatherdpd	(%rsi,%ymm14,8), %zmm11 {%k1}
	vpcmpeqd	%ymm1, %ymm24, %k1
	vblendmpd	%zmm29, %zmm30, %zmm14 {%k2}
	vpcmpeqd	%ymm2, %ymm26, %k2
	vmovapd	%zmm15, %zmm12 {%k1} {z}
	vfmadd231pd	%zmm12, %zmm27, %zmm14  # zmm14 = (zmm27 * zmm12) + zmm14
	vpaddd	%ymm18, %ymm24, %ymm12
	kxnorw	%k0, %k0, %k1
	vgatherdpd	(%rsi,%ymm12,8), %zmm16 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm12, %xmm12, %xmm12
	vgatherdpd	(%rsi,%ymm17,8), %zmm12 {%k1}
	vpcmpeqd	%ymm2, %ymm24, %k1
	vblendmpd	%zmm29, %zmm30, %zmm17 {%k2}
	vpcmpeqd	%ymm7, %ymm24, %k2
	vmulpd	%zmm28, %zmm11, %zmm11
	vfmadd231pd	%zmm13, %zmm25, %zmm11  # zmm11 = (zmm25 * zmm13) + zmm11
	vmovapd	%zmm15, %zmm13 {%k1} {z}
	vpcmpeqd	%ymm7, %ymm26, %k1
	vfmadd231pd	%zmm13, %zmm27, %zmm17  # zmm17 = (zmm27 * zmm13) + zmm17
	vmovapd	%zmm15, %zmm13 {%k2} {z}
	vpaddd	%ymm21, %ymm24, %ymm26
	vmulpd	%zmm12, %zmm28, %zmm12
	vmovapd	%zmm29, %zmm30 {%k1}
	vfmadd231pd	%zmm13, %zmm27, %zmm30  # zmm30 = (zmm27 * zmm13) + zmm30
	vpaddd	%ymm20, %ymm24, %ymm13
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm24, %xmm24, %xmm24
	vgatherdpd	(%rsi,%ymm13,8), %zmm24 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm13, %xmm13, %xmm13
	vgatherdpd	(%rsi,%ymm26,8), %zmm13 {%k1}
	vcmpeqpd	%zmm3, %zmm22, %k1
	vpcmpgtd	.LCPI0_3(%rip){1to8}, %ymm23, %k1 {%k1}
	vfmadd231pd	%zmm16, %zmm25, %zmm12  # zmm12 = (zmm25 * zmm16) + zmm12
	vaddpd	%zmm11, %zmm14, %zmm11
	vmovupd	64(%rcx,%rbx,8), %zmm14
	vaddpd	%zmm12, %zmm17, %zmm12
	vmulpd	%zmm13, %zmm28, %zmm13
	vfmadd231pd	%zmm24, %zmm25, %zmm13  # zmm13 = (zmm25 * zmm24) + zmm13
	vmovapd	%zmm4, %zmm10 {%k1}
	vmovapd	%zmm5, %zmm11 {%k1}
	vmovapd	%zmm6, %zmm12 {%k1}
	vmulpd	%zmm10, %zmm14, %zmm10
	vmulpd	%zmm11, %zmm14, %zmm11
	vmulpd	%zmm12, %zmm14, %zmm12
	vaddpd	%zmm13, %zmm30, %zmm13
	vmovupd	%zmm10, 64(%r11,%rbx,8)
	vmovupd	%zmm11, 64(%r10,%rbx,8)
	vmovupd	%zmm12, 64(%r9,%rbx,8)
	vmovapd	%zmm8, %zmm13 {%k1}
	vmulpd	%zmm13, %zmm14, %zmm13
	vmovupd	%zmm13, 64(%rax,%rbx,8)
	addq	$8, %rbx
	cmpq	$56, %rbx
	jb	.LBB0_1
# %bb.2:
	popq	%rbx
	vzeroupper
	retq
.Lfunc_end0:
	.size	vdw_spline_tile64_b4, .Lfunc_end0-vdw_spline_tile64_b4
                                        # -- End function
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0                          # -- Begin function vdw_spline_theta_b4_plane
.LCPI1_0:
	.quad	0x3ff0000000000000              # double 1
.LCPI1_2:
	.quad	0x4018000000000000              # double 6
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI1_1:
	.long	18                              # 0x12
.LCPI1_3:
	.long	17                              # 0x11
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
	.text
	.globl	vdw_spline_theta_b4_plane
	.p2align	4
	.type	vdw_spline_theta_b4_plane,@function
vdw_spline_theta_b4_plane:              # @vdw_spline_theta_b4_plane
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movl	56(%rsp), %r12d
	cmpl	$19, %r12d
	leal	1(%r12), %ebp
	leal	2(%r12), %r14d
	leal	3(%r12), %r15d
	sete	%r13b
	cmpl	$19, %ebp
	sete	%r11b
	cmpl	$19, %r14d
	sete	%r10b
	cmpl	$19, %r15d
	sete	%al
	testq	%rdi, %rdi
	jle	.LBB1_5
# %bb.1:                                # %.lr.ph
	vmovsd	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0]
	movl	%r11d, -108(%rsp)               # 4-byte Spill
	kmovd	%r13d, %k1
	movl	%r10d, -104(%rsp)               # 4-byte Spill
	movl	%eax, -72(%rsp)                 # 4-byte Spill
	vpbroadcastd	%r14d, %ymm4
	vbroadcastsd	.LCPI1_2(%rip), %zmm17  # zmm17 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vpbroadcastd	.LCPI1_1(%rip), %ymm18  # ymm18 = [18,18,18,18,18,18,18,18]
	vbroadcastss	.LCPI1_3(%rip), %ymm15  # ymm15 = [17,17,17,17,17,17,17,17]
	vpbroadcastd	.LCPI1_4(%rip), %ymm20  # ymm20 = [20,20,20,20,20,20,20,20]
	vpbroadcastd	.LCPI1_5(%rip), %ymm16  # ymm16 = [21,21,21,21,21,21,21,21]
	vpbroadcastd	.LCPI1_6(%rip), %ymm19  # ymm19 = [40,40,40,40,40,40,40,40]
	vpbroadcastd	.LCPI1_7(%rip), %ymm21  # ymm21 = [41,41,41,41,41,41,41,41]
	movq	88(%rsp), %rax
	movq	80(%rsp), %r10
	movq	72(%rsp), %r11
	movq	64(%rsp), %rbx
	vpbroadcastd	%ebp, %ymm2
	vpbroadcastd	%r15d, %ymm26
	vpcmpeqd	%ymm8, %ymm8, %ymm8
	xorl	%r14d, %r14d
	vxorpd	%xmm12, %xmm12, %xmm12
	movl	-108(%rsp), %r13d               # 4-byte Reload
	vmovsd	%xmm0, %xmm0, %xmm1 {%k1} {z}
	kmovd	%r13d, %k1
	movl	-104(%rsp), %r13d               # 4-byte Reload
	vmovdqu	%ymm4, -104(%rsp)               # 32-byte Spill
	vbroadcastsd	.LCPI1_0(%rip), %zmm4   # zmm4 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vmovsd	%xmm0, %xmm0, %xmm3 {%k1} {z}
	vbroadcastsd	%xmm1, %zmm1
	vbroadcastsd	%xmm3, %zmm3
	kmovd	%r13d, %k1
	movl	-72(%rsp), %r13d                # 4-byte Reload
	vmovsd	%xmm0, %xmm0, %xmm5 {%k1} {z}
	vbroadcastsd	%xmm5, %zmm5
	kmovd	%r13d, %k1
	vmovsd	%xmm0, %xmm0, %xmm7 {%k1} {z}
	vpbroadcastd	%r12d, %ymm0
	vbroadcastsd	%xmm7, %zmm7
	.p2align	4
.LBB1_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB1_3 Depth 2
	vbroadcastsd	152(%rsi), %zmm6
	movq	$-8, %r15
	vmovups	%zmm6, -72(%rsp)                # 64-byte Spill
	.p2align	4
.LBB1_3:                                #   Parent Loop BB1_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vpaddd	32(%r9,%r15,4), %ymm8, %ymm23
	vpxor	%xmm9, %xmm9, %xmm9
	kxnorw	%k0, %k0, %k1
	vmovdqa64	%ymm26, %ymm14
	vmovupd	64(%rcx,%r15,8), %zmm22
	vxorpd	%xmm25, %xmm25, %xmm25
	vxorpd	%xmm10, %xmm10, %xmm10
	vmovdqa	%ymm2, %ymm6
	vpmaxsd	%ymm9, %ymm23, %ymm9
	vpminsd	%ymm18, %ymm9, %ymm24
	vpxor	%xmm9, %xmm9, %xmm9
	vpsubd	%ymm8, %ymm24, %ymm26
	vgatherdpd	(%rsi,%ymm24,8), %zmm9 {%k1}
	kxnorw	%k0, %k0, %k1
	vpaddd	%ymm21, %ymm24, %ymm8
	vgatherdpd	(%rsi,%ymm26,8), %zmm25 {%k1}
	kxnorw	%k0, %k0, %k1
	vpcmpeqd	%ymm0, %ymm26, %k2
	vgatherdpd	(%rdx,%ymm24,8), %zmm10 {%k1}
	kxnorw	%k0, %k0, %k1
	vsubpd	%zmm9, %zmm25, %zmm28
	vsubpd	%zmm22, %zmm25, %zmm25
	vsubpd	%zmm9, %zmm22, %zmm9
	vmulpd	%zmm28, %zmm28, %zmm27
	vdivpd	%zmm28, %zmm9, %zmm29
	vdivpd	%zmm17, %zmm27, %zmm30
	vdivpd	%zmm28, %zmm25, %zmm27
	vmulpd	%zmm27, %zmm27, %zmm9
	vfmsub132pd	%zmm27, %zmm27, %zmm9   # zmm9 = (zmm9 * zmm27) - zmm27
	vmulpd	%zmm9, %zmm30, %zmm25
	vmulpd	%zmm29, %zmm29, %zmm9
	vfmsub132pd	%zmm29, %zmm29, %zmm9   # zmm9 = (zmm9 * zmm29) - zmm29
	vmulpd	%zmm9, %zmm30, %zmm28
	vxorpd	%xmm9, %xmm9, %xmm9
	vgatherdpd	(%rdx,%ymm26,8), %zmm9 {%k1}
	vmulpd	%zmm12, %zmm29, %zmm30
	vpcmpeqd	%ymm0, %ymm24, %k1
	vxorpd	%xmm12, %xmm12, %xmm12
	vmovapd	%zmm4, %zmm11 {%k1} {z}
	kxnorw	%k0, %k0, %k1
	vblendmpd	%zmm29, %zmm30, %zmm31 {%k2}
	vpcmpeqd	%ymm2, %ymm26, %k2
	vfmadd231pd	%zmm11, %zmm27, %zmm31  # zmm31 = (zmm27 * zmm11) + zmm31
	vpaddd	%ymm16, %ymm24, %ymm11
	vblendmpd	%zmm29, %zmm30, %zmm13 {%k2}
	vmulpd	%zmm28, %zmm9, %zmm9
	vfmadd231pd	%zmm10, %zmm25, %zmm9   # zmm9 = (zmm25 * zmm10) + zmm9
	vpaddd	%ymm20, %ymm24, %ymm10
	vgatherdpd	(%rdx,%ymm10,8), %zmm12 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm10, %xmm10, %xmm10
	vgatherdpd	(%rdx,%ymm11,8), %zmm10 {%k1}
	vpcmpeqd	%ymm2, %ymm24, %k1
	vmovdqa	%ymm0, %ymm2
	vmovdqa64	%ymm21, %ymm0
	vmovdqa64	%ymm19, %ymm21
	vmovapd	%zmm4, %zmm11 {%k1} {z}
	vfmadd231pd	%zmm11, %zmm27, %zmm13  # zmm13 = (zmm27 * zmm11) + zmm13
	vpaddd	%ymm19, %ymm24, %ymm11
	kxnorw	%k0, %k0, %k1
	vmovapd	%ymm15, %ymm19
	vxorpd	%xmm15, %xmm15, %xmm15
	vgatherdpd	(%rdx,%ymm11,8), %zmm15 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm11, %xmm11, %xmm11
	vaddpd	%zmm9, %zmm31, %zmm9
	vgatherdpd	(%rdx,%ymm8,8), %zmm11 {%k1}
	vmovdqu	-104(%rsp), %ymm8               # 32-byte Reload
	vmulpd	%zmm28, %zmm10, %zmm10
	vmulpd	%zmm11, %zmm28, %zmm11
	vfmadd231pd	%zmm12, %zmm25, %zmm10  # zmm10 = (zmm25 * zmm12) + zmm10
	vpcmpeqd	%ymm8, %ymm24, %k1
	vpcmpeqd	%ymm8, %ymm26, %k2
	vfmadd231pd	%zmm15, %zmm25, %zmm11  # zmm11 = (zmm25 * zmm15) + zmm11
	vpbroadcastd	.LCPI1_9(%rip), %ymm15  # ymm15 = [61,61,61,61,61,61,61,61]
	vmovapd	%zmm7, %zmm8
	vmovapd	%zmm5, %zmm7
	vmovapd	%zmm3, %zmm5
	vmovapd	%zmm1, %zmm3
	vmovdqa64	%ymm16, %ymm1
	vmovapd	%zmm4, %zmm12 {%k1} {z}
	vpcmpeqd	%ymm14, %ymm26, %k1
	vmovdqa64	%ymm14, %ymm26
	vpbroadcastd	.LCPI1_8(%rip), %ymm14  # ymm14 = [60,60,60,60,60,60,60,60]
	vblendmpd	%zmm29, %zmm30, %zmm16 {%k2}
	vpcmpeqd	%ymm26, %ymm24, %k2
	vaddpd	%zmm10, %zmm13, %zmm10
	vmovupd	64(%r8,%r15,8), %zmm13
	vfmadd231pd	%zmm12, %zmm27, %zmm16  # zmm16 = (zmm27 * zmm12) + zmm16
	vmovapd	%zmm29, %zmm30 {%k1}
	vmovapd	%zmm4, %zmm12 {%k2} {z}
	vfmadd231pd	%zmm12, %zmm27, %zmm30  # zmm30 = (zmm27 * zmm12) + zmm30
	kxnorw	%k0, %k0, %k1
	vaddpd	%zmm11, %zmm16, %zmm11
	vmovdqa64	%ymm1, %ymm16
	vmovapd	%zmm3, %zmm1
	vmovapd	%zmm5, %zmm3
	vmovapd	%zmm7, %zmm5
	vmovapd	%zmm8, %zmm7
	vpcmpeqd	%ymm8, %ymm8, %ymm8
	vpaddd	%ymm15, %ymm24, %ymm15
	vpaddd	%ymm14, %ymm24, %ymm12
	vxorpd	%xmm24, %xmm24, %xmm24
	vgatherdpd	(%rdx,%ymm12,8), %zmm24 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm12, %xmm12, %xmm12
	vgatherdpd	(%rdx,%ymm15,8), %zmm12 {%k1}
	vcmpeqpd	-72(%rsp), %zmm22, %k1          # 64-byte Folded Reload
	vmovapd	%ymm19, %ymm15
	vmovdqa64	%ymm21, %ymm19
	vmovdqa64	%ymm0, %ymm21
	vmovdqa	%ymm2, %ymm0
	vmovdqa	%ymm6, %ymm2
	vmulpd	%zmm12, %zmm28, %zmm12
	vfmadd231pd	%zmm24, %zmm25, %zmm12  # zmm12 = (zmm25 * zmm24) + zmm12
	vpcmpgtd	%ymm15, %ymm23, %k1 {%k1}
	vmovapd	%zmm1, %zmm9 {%k1}
	vmovapd	%zmm3, %zmm10 {%k1}
	vmovapd	%zmm5, %zmm11 {%k1}
	vmulpd	%zmm9, %zmm13, %zmm9
	vmulpd	%zmm10, %zmm13, %zmm10
	vmulpd	%zmm11, %zmm13, %zmm11
	vaddpd	%zmm12, %zmm30, %zmm12
	vmovupd	%zmm9, 64(%rbx,%r15,8)
	vmovupd	%zmm10, 64(%r11,%r15,8)
	vmovupd	%zmm11, 64(%r10,%r15,8)
	vmovapd	%zmm7, %zmm12 {%k1}
	vmulpd	%zmm12, %zmm13, %zmm12
	vmovupd	%zmm12, 64(%rax,%r15,8)
	addq	$8, %r15
	vxorpd	%xmm12, %xmm12, %xmm12
	cmpq	$56, %r15
	jb	.LBB1_3
# %bb.4:                                #   in Loop: Header=BB1_2 Depth=1
	addq	$64, %r14
	addq	$512, %rax                      # imm = 0x200
	addq	$512, %r10                      # imm = 0x200
	addq	$512, %r11                      # imm = 0x200
	addq	$512, %rbx                      # imm = 0x200
	addq	$512, %r8                       # imm = 0x200
	addq	$256, %r9                       # imm = 0x100
	addq	$512, %rcx                      # imm = 0x200
	cmpq	%rdi, %r14
	jl	.LBB1_2
.LBB1_5:                                # %._crit_edge
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end1:
	.size	vdw_spline_theta_b4_plane, .Lfunc_end1-vdw_spline_theta_b4_plane
                                        # -- End function
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0                          # -- Begin function vdw_spline_tile64_b8
.LCPI2_0:
	.quad	0x3ff0000000000000              # double 1
.LCPI2_2:
	.quad	0x4018000000000000              # double 6
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI2_1:
	.long	18                              # 0x12
.LCPI2_3:
	.long	17                              # 0x11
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
.LCPI2_10:
	.long	80                              # 0x50
.LCPI2_11:
	.long	81                              # 0x51
.LCPI2_12:
	.long	100                             # 0x64
.LCPI2_13:
	.long	101                             # 0x65
.LCPI2_14:
	.long	120                             # 0x78
.LCPI2_15:
	.long	121                             # 0x79
.LCPI2_16:
	.long	140                             # 0x8c
.LCPI2_17:
	.long	141                             # 0x8d
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI2_18:
	.zero	32
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
.LCPI2_19:
	.zero	64
	.text
	.globl	vdw_spline_tile64_b8
	.p2align	4
	.type	vdw_spline_tile64_b8,@function
vdw_spline_tile64_b8:                   # @vdw_spline_tile64_b8
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	subq	$520, %rsp                      # imm = 0x208
	vmovsd	.LCPI2_0(%rip), %xmm7           # xmm7 = [1.0E+0,0.0E+0]
                                        # kill: def $r9d killed $r9d def $r9
	leal	1(%r9), %r10d
	cmpl	$19, %r9d
	leal	2(%r9), %r11d
	leal	3(%r9), %ebx
	leal	4(%r9), %r14d
	leal	5(%r9), %r15d
	leal	6(%r9), %r12d
	vbroadcastsd	.LCPI2_0(%rip), %zmm23  # zmm23 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	leal	7(%r9), %ebp
	vpbroadcastd	%r9d, %ymm2
	movq	624(%rsp), %r9
	movq	$-8, %r13
	sete	%al
	cmpl	$19, %r10d
	vpbroadcastd	%r10d, %ymm1
	vmovdqu	%ymm2, -96(%rsp)                # 32-byte Spill
	movq	616(%rsp), %r10
	vpbroadcastd	%r11d, %ymm2
	vpbroadcastd	%ebx, %ymm3
	vpbroadcastd	%r14d, %ymm4
	vpbroadcastd	%r15d, %ymm5
	vpbroadcastd	%r12d, %ymm6
	vpbroadcastd	%ebp, %ymm15
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %r11d
	vmovdqu	%ymm1, -128(%rsp)               # 32-byte Spill
	movq	608(%rsp), %r11
	vmovsd	%xmm7, %xmm7, %xmm8 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %ebx
	movq	600(%rsp), %rbx
	vmovsd	%xmm7, %xmm7, %xmm9 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %r14d
	vbroadcastsd	%xmm8, %zmm8
	movq	592(%rsp), %r14
	vmovsd	%xmm7, %xmm7, %xmm10 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %r15d
	vbroadcastsd	%xmm9, %zmm1
	movq	584(%rsp), %r15
	vmovsd	%xmm7, %xmm7, %xmm11 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %r12d
	vmovupd	%zmm8, 384(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm10, %zmm8
	movq	576(%rsp), %r12
	vmovsd	%xmm7, %xmm7, %xmm12 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	cmpl	$19, %ebp
	vmovupd	%zmm1, 320(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm11, %zmm1
	vmovsd	%xmm7, %xmm7, %xmm13 {%k1} {z}
	kmovd	%eax, %k1
	sete	%al
	vmovupd	%zmm8, 256(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm12, %zmm8
	vmovsd	%xmm7, %xmm7, %xmm14 {%k1} {z}
	vbroadcastsd	152(%rdi), %zmm0
	kmovd	%eax, %k1
	movq	632(%rsp), %rax
	vmovupd	%zmm1, 192(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm13, %zmm1
	vmovupd	%zmm8, 128(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm14, %zmm8
	vmovupd	%zmm1, 64(%rsp)                 # 64-byte Spill
	vmovupd	%zmm8, (%rsp)                   # 64-byte Spill
	vmovsd	%xmm7, %xmm7, %xmm7 {%k1} {z}
	vmovupd	%zmm0, 448(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm7, %zmm1
	vmovupd	%zmm1, -64(%rsp)                # 64-byte Spill
	.p2align	4
.LBB2_1:                                # =>This Inner Loop Header: Depth=1
	vpcmpeqd	%ymm0, %ymm0, %ymm0
	vpaddd	32(%r8,%r13,4), %ymm0, %ymm26
	vmovupd	64(%rdx,%r13,8), %zmm25
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm14, %xmm14, %xmm14
	vpmaxsd	.LCPI2_18(%rip), %ymm26, %ymm8
	vpminsd	.LCPI2_1(%rip){1to8}, %ymm8, %ymm27
	vpaddd	.LCPI2_9(%rip){1to8}, %ymm27, %ymm1
	vpxor	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rdi,%ymm27,8), %zmm8 {%k1}
	vpsubd	%ymm0, %ymm27, %ymm29
	kxnorw	%k0, %k0, %k1
	vmovdqu	-96(%rsp), %ymm0                # 32-byte Reload
	vgatherdpd	(%rdi,%ymm29,8), %zmm9 {%k1}
	kxnorw	%k0, %k0, %k1
	vsubpd	%zmm8, %zmm9, %zmm10
	vsubpd	%zmm25, %zmm9, %zmm9
	vsubpd	%zmm8, %zmm25, %zmm8
	vpcmpeqd	%ymm0, %ymm29, %k2
	vmulpd	%zmm10, %zmm10, %zmm11
	vdivpd	%zmm10, %zmm9, %zmm30
	vdivpd	.LCPI2_2(%rip){1to8}, %zmm11, %zmm11
	vdivpd	%zmm10, %zmm8, %zmm19
	vxorpd	%xmm9, %xmm9, %xmm9
	vmulpd	%zmm30, %zmm30, %zmm8
	vfmsub132pd	%zmm30, %zmm30, %zmm8   # zmm8 = (zmm8 * zmm30) - zmm30
	vmulpd	%zmm8, %zmm11, %zmm28
	vmulpd	%zmm19, %zmm19, %zmm8
	vfmsub132pd	%zmm19, %zmm19, %zmm8   # zmm8 = (zmm8 * zmm19) - zmm19
	vmulpd	%zmm8, %zmm11, %zmm31
	vxorpd	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rsi,%ymm27,8), %zmm8 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm11, %xmm11, %xmm11
	vgatherdpd	(%rsi,%ymm29,8), %zmm9 {%k1}
	vmulpd	.LCPI2_19(%rip), %zmm19, %zmm18
	vpcmpeqd	%ymm0, %ymm27, %k1
	vmovdqu	-128(%rsp), %ymm0               # 32-byte Reload
	vmovapd	%zmm23, %zmm10 {%k1} {z}
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm31, %zmm9, %zmm21
	vpaddd	.LCPI2_5(%rip){1to8}, %ymm27, %ymm9
	vfmadd231pd	%zmm8, %zmm28, %zmm21   # zmm21 = (zmm28 * zmm8) + zmm21
	vpaddd	.LCPI2_4(%rip){1to8}, %ymm27, %ymm8
	vblendmpd	%zmm19, %zmm18, %zmm20 {%k2}
	vpcmpeqd	%ymm0, %ymm29, %k2
	vfmadd231pd	%zmm10, %zmm30, %zmm20  # zmm20 = (zmm30 * zmm10) + zmm20
	vxorpd	%xmm10, %xmm10, %xmm10
	vblendmpd	%zmm19, %zmm18, %zmm22 {%k2}
	vpcmpeqd	%ymm2, %ymm29, %k2
	vblendmpd	%zmm19, %zmm18, %zmm17 {%k2}
	vpcmpeqd	%ymm3, %ymm29, %k2
	vgatherdpd	(%rsi,%ymm8,8), %zmm10 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rsi,%ymm9,8), %zmm8 {%k1}
	vpcmpeqd	%ymm0, %ymm27, %k1
	vpxor	%xmm0, %xmm0, %xmm0
	vmovapd	%zmm23, %zmm9 {%k1} {z}
	vfmadd231pd	%zmm9, %zmm30, %zmm22   # zmm22 = (zmm30 * zmm9) + zmm22
	vpaddd	.LCPI2_7(%rip){1to8}, %ymm27, %ymm9
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm31, %zmm8, %zmm24
	vpaddd	.LCPI2_6(%rip){1to8}, %ymm27, %ymm8
	vfmadd231pd	%zmm10, %zmm28, %zmm24  # zmm24 = (zmm28 * zmm10) + zmm24
	vxorpd	%xmm10, %xmm10, %xmm10
	vgatherdpd	(%rsi,%ymm8,8), %zmm10 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rsi,%ymm9,8), %zmm8 {%k1}
	vpcmpeqd	%ymm2, %ymm27, %k1
	vmovapd	%zmm23, %zmm9 {%k1} {z}
	vfmadd231pd	%zmm9, %zmm30, %zmm17   # zmm17 = (zmm30 * zmm9) + zmm17
	vpaddd	.LCPI2_8(%rip){1to8}, %ymm27, %ymm9
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm8, %zmm31, %zmm8
	vfmadd231pd	%zmm10, %zmm28, %zmm8   # zmm8 = (zmm28 * zmm10) + zmm8
	vgatherdpd	(%rsi,%ymm9,8), %zmm11 {%k1}
	kxnorw	%k0, %k0, %k1
	vblendmpd	%zmm19, %zmm18, %zmm9 {%k2}
	vpcmpeqd	%ymm4, %ymm29, %k2
	vgatherdpd	(%rsi,%ymm1,8), %zmm12 {%k1}
	vpcmpeqd	%ymm3, %ymm27, %k1
	vpaddd	.LCPI2_10(%rip){1to8}, %ymm27, %ymm1
	vmovapd	%zmm23, %zmm10 {%k1} {z}
	vfmadd231pd	%zmm10, %zmm30, %zmm9   # zmm9 = (zmm30 * zmm10) + zmm9
	kxnorw	%k0, %k0, %k1
	vaddpd	%zmm8, %zmm17, %zmm8
	vmovupd	128(%rsp), %zmm17               # 64-byte Reload
	vmulpd	%zmm12, %zmm31, %zmm10
	vpaddd	.LCPI2_11(%rip){1to8}, %ymm27, %ymm12
	vgatherdpd	(%rsi,%ymm1,8), %zmm13 {%k1}
	kxnorw	%k0, %k0, %k1
	vfmadd231pd	%zmm11, %zmm28, %zmm10  # zmm10 = (zmm28 * zmm11) + zmm10
	vblendmpd	%zmm19, %zmm18, %zmm11 {%k2}
	vpaddd	.LCPI2_13(%rip){1to8}, %ymm27, %ymm1
	vpcmpeqd	%ymm5, %ymm29, %k2
	vaddpd	%zmm10, %zmm9, %zmm9
	vgatherdpd	(%rsi,%ymm12,8), %zmm7 {%k1}
	vpcmpeqd	%ymm4, %ymm27, %k1
	vmovapd	%zmm23, %zmm12 {%k1} {z}
	vfmadd231pd	%zmm12, %zmm30, %zmm11  # zmm11 = (zmm30 * zmm12) + zmm11
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm7, %zmm31, %zmm12
	vpaddd	.LCPI2_12(%rip){1to8}, %ymm27, %ymm7
	vfmadd231pd	%zmm13, %zmm28, %zmm12  # zmm12 = (zmm28 * zmm13) + zmm12
	vblendmpd	%zmm19, %zmm18, %zmm13 {%k2}
	vpcmpeqd	%ymm6, %ymm29, %k2
	vaddpd	%zmm12, %zmm11, %zmm10
	vmovupd	64(%rcx,%r13,8), %zmm11
	vmovupd	384(%rsp), %zmm12               # 64-byte Reload
	vgatherdpd	(%rsi,%ymm7,8), %zmm14 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm7, %xmm7, %xmm7
	vgatherdpd	(%rsi,%ymm1,8), %zmm7 {%k1}
	vpcmpeqd	%ymm5, %ymm27, %k1
	vblendmpd	%zmm19, %zmm18, %zmm1 {%k2}
	vpcmpeqd	%ymm15, %ymm27, %k2
	vmovapd	%zmm23, %zmm16 {%k1} {z}
	vfmadd231pd	%zmm16, %zmm30, %zmm13  # zmm13 = (zmm30 * zmm16) + zmm13
	vpaddd	.LCPI2_15(%rip){1to8}, %ymm27, %ymm16
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm7, %zmm31, %zmm7
	vfmadd231pd	%zmm14, %zmm28, %zmm7   # zmm7 = (zmm28 * zmm14) + zmm7
	vpaddd	.LCPI2_14(%rip){1to8}, %ymm27, %ymm14
	vaddpd	%zmm7, %zmm13, %zmm7
	vmovupd	320(%rsp), %zmm13               # 64-byte Reload
	vgatherdpd	(%rsi,%ymm14,8), %zmm0 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm14, %xmm14, %xmm14
	vgatherdpd	(%rsi,%ymm16,8), %zmm14 {%k1}
	vpcmpeqd	%ymm6, %ymm27, %k1
	vmovapd	%zmm23, %zmm16 {%k1} {z}
	vpcmpeqd	%ymm15, %ymm29, %k1
	vfmadd231pd	%zmm16, %zmm30, %zmm1   # zmm1 = (zmm30 * zmm16) + zmm1
	vpaddd	.LCPI2_17(%rip){1to8}, %ymm27, %ymm16
	vmovapd	%zmm19, %zmm18 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm19, %xmm19, %xmm19
	vmulpd	%zmm14, %zmm31, %zmm14
	vfmadd231pd	%zmm0, %zmm28, %zmm14   # zmm14 = (zmm28 * zmm0) + zmm14
	vmovapd	%zmm23, %zmm0 {%k2} {z}
	vfmadd231pd	%zmm0, %zmm30, %zmm18   # zmm18 = (zmm30 * zmm0) + zmm18
	vpaddd	.LCPI2_16(%rip){1to8}, %ymm27, %ymm0
	vaddpd	%zmm14, %zmm1, %zmm1
	vmovupd	256(%rsp), %zmm14               # 64-byte Reload
	vgatherdpd	(%rsi,%ymm0,8), %zmm19 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm0, %xmm0, %xmm0
	vgatherdpd	(%rsi,%ymm16,8), %zmm0 {%k1}
	vcmpeqpd	448(%rsp), %zmm25, %k1          # 64-byte Folded Reload
	vaddpd	%zmm21, %zmm20, %zmm16
	vpcmpgtd	.LCPI2_3(%rip){1to8}, %ymm26, %k1 {%k1}
	vmulpd	%zmm0, %zmm31, %zmm0
	vfmadd231pd	%zmm19, %zmm28, %zmm0   # zmm0 = (zmm28 * zmm19) + zmm0
	vaddpd	%zmm24, %zmm22, %zmm19
	vmovapd	%zmm12, %zmm16 {%k1}
	vmulpd	%zmm16, %zmm11, %zmm12
	vmovupd	192(%rsp), %zmm16               # 64-byte Reload
	vmovapd	%zmm17, %zmm10 {%k1}
	vmovupd	(%rsp), %zmm17                  # 64-byte Reload
	vmovapd	%zmm14, %zmm8 {%k1}
	vmulpd	%zmm8, %zmm11, %zmm8
	vmulpd	%zmm10, %zmm11, %zmm10
	vmovapd	%zmm13, %zmm19 {%k1}
	vmulpd	%zmm19, %zmm11, %zmm13
	vaddpd	%zmm0, %zmm18, %zmm0
	vmovupd	%zmm12, 64(%r12,%r13,8)
	vmovupd	%zmm13, 64(%r15,%r13,8)
	vmovupd	%zmm8, 64(%r14,%r13,8)
	vmovapd	%zmm16, %zmm9 {%k1}
	vmovupd	64(%rsp), %zmm16                # 64-byte Reload
	vmovapd	%zmm17, %zmm1 {%k1}
	vmulpd	%zmm9, %zmm11, %zmm9
	vmulpd	%zmm1, %zmm11, %zmm1
	vmovupd	%zmm9, 64(%rbx,%r13,8)
	vmovupd	%zmm10, 64(%r11,%r13,8)
	vmovapd	%zmm16, %zmm7 {%k1}
	vmovupd	-64(%rsp), %zmm16               # 64-byte Reload
	vmulpd	%zmm7, %zmm11, %zmm7
	vmovupd	%zmm7, 64(%r10,%r13,8)
	vmovupd	%zmm1, 64(%r9,%r13,8)
	vmovapd	%zmm16, %zmm0 {%k1}
	vmulpd	%zmm0, %zmm11, %zmm0
	vmovupd	%zmm0, 64(%rax,%r13,8)
	addq	$8, %r13
	cmpq	$56, %r13
	jb	.LBB2_1
# %bb.2:
	addq	$520, %rsp                      # imm = 0x208
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end2:
	.size	vdw_spline_tile64_b8, .Lfunc_end2-vdw_spline_tile64_b8
                                        # -- End function
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0                          # -- Begin function vdw_spline_theta_b8_plane
.LCPI3_0:
	.quad	0x3ff0000000000000              # double 1
.LCPI3_2:
	.quad	0x4018000000000000              # double 6
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI3_1:
	.long	18                              # 0x12
.LCPI3_3:
	.long	17                              # 0x11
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
.LCPI3_10:
	.long	80                              # 0x50
.LCPI3_11:
	.long	81                              # 0x51
.LCPI3_12:
	.long	100                             # 0x64
.LCPI3_13:
	.long	101                             # 0x65
.LCPI3_14:
	.long	120                             # 0x78
.LCPI3_15:
	.long	121                             # 0x79
.LCPI3_16:
	.long	140                             # 0x8c
.LCPI3_17:
	.long	141                             # 0x8d
	.text
	.globl	vdw_spline_theta_b8_plane
	.p2align	4
	.type	vdw_spline_theta_b8_plane,@function
vdw_spline_theta_b8_plane:              # @vdw_spline_theta_b8_plane
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	subq	$600, %rsp                      # imm = 0x258
	movl	656(%rsp), %r10d
	movq	%rdi, -120(%rsp)                # 8-byte Spill
	leal	1(%r10), %r11d
	cmpl	$19, %r10d
	leal	2(%r10), %ebx
	leal	3(%r10), %r14d
	leal	4(%r10), %ebp
	leal	5(%r10), %r12d
	leal	6(%r10), %r13d
	sete	%al
	cmpl	$19, %r11d
	movl	%r11d, -112(%rsp)               # 4-byte Spill
	movl	%ebx, 208(%rsp)                 # 4-byte Spill
	movl	%r14d, 272(%rsp)                # 4-byte Spill
	movl	%ebp, -80(%rsp)                 # 4-byte Spill
	sete	%r11b
	cmpl	$19, %ebx
	sete	%bl
	cmpl	$19, %r14d
	sete	%r14b
	cmpl	$19, %ebp
	sete	%bpl
	cmpl	$19, %r12d
	movl	%r14d, 16(%rsp)                 # 4-byte Spill
	movl	%ebp, 144(%rsp)                 # 4-byte Spill
	sete	%r15b
	cmpl	$19, %r13d
	leal	7(%r10), %ebp
	sete	%r14b
	cmpl	$19, %ebp
	movl	%ebp, -48(%rsp)                 # 4-byte Spill
	sete	%bpl
	movl	%r14d, 80(%rsp)                 # 4-byte Spill
	testq	%rdi, %rdi
	jle	.LBB3_5
# %bb.1:                                # %.lr.ph
	movl	-112(%rsp), %edi                # 4-byte Reload
	kmovd	%eax, %k1
	movl	16(%rsp), %eax                  # 4-byte Reload
	vmovsd	.LCPI3_0(%rip), %xmm7           # xmm7 = [1.0E+0,0.0E+0]
	kmovd	%r15d, %k6
	kmovd	%r11d, %k2
	vbroadcastsd	.LCPI3_0(%rip), %zmm22  # zmm22 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	vbroadcastss	.LCPI3_3(%rip), %ymm23  # ymm23 = [17,17,17,17,17,17,17,17]
	vpbroadcastd	.LCPI3_4(%rip), %ymm24  # ymm24 = [20,20,20,20,20,20,20,20]
	kmovd	%ebx, %k3
	vpbroadcastd	%r13d, %ymm6
	vpbroadcastd	%r12d, %ymm5
	movq	704(%rsp), %r11
	movq	696(%rsp), %rbx
	movq	688(%rsp), %r14
	movq	680(%rsp), %r15
	movq	672(%rsp), %r12
	movq	664(%rsp), %r13
	vmovdqu	%ymm6, -112(%rsp)               # 32-byte Spill
	vpcmpeqd	%ymm6, %ymm6, %ymm6
	vpbroadcastd	%edi, %ymm1
	movl	208(%rsp), %edi                 # 4-byte Reload
	kmovd	%eax, %k4
	movl	144(%rsp), %eax                 # 4-byte Reload
	vmovsd	%xmm7, %xmm7, %xmm13 {%k6} {z}
	vmovsd	%xmm7, %xmm7, %xmm9 {%k2} {z}
	vmovsd	%xmm7, %xmm7, %xmm8 {%k1} {z}
	vmovsd	%xmm7, %xmm7, %xmm10 {%k3} {z}
	vmovsd	%xmm7, %xmm7, %xmm11 {%k4} {z}
	kmovd	%ebp, %k1
	vbroadcastsd	%xmm13, %zmm20
	vbroadcastsd	.LCPI3_2(%rip), %zmm13  # zmm13 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vbroadcastsd	%xmm9, %zmm16
	vpbroadcastd	.LCPI3_1(%rip), %ymm9   # ymm9 = [18,18,18,18,18,18,18,18]
	vbroadcastsd	%xmm8, %zmm2
	vbroadcastsd	%xmm10, %zmm17
	vbroadcastsd	%xmm11, %zmm18
	vpbroadcastd	%edi, %ymm14
	movl	272(%rsp), %edi                 # 4-byte Reload
	kmovd	%eax, %k5
	movl	80(%rsp), %eax                  # 4-byte Reload
	vmovsd	%xmm7, %xmm7, %xmm12 {%k5} {z}
	vmovupd	%zmm17, 144(%rsp)               # 64-byte Spill
	vmovupd	%zmm18, 80(%rsp)                # 64-byte Spill
	vmovupd	%zmm20, 528(%rsp)               # 64-byte Spill
	vmovupd	%zmm16, 400(%rsp)               # 64-byte Spill
	vmovupd	%zmm2, 336(%rsp)                # 64-byte Spill
	vbroadcastsd	%xmm12, %zmm19
	vxorpd	%xmm12, %xmm12, %xmm12
	vmovupd	%zmm19, 16(%rsp)                # 64-byte Spill
	vpbroadcastd	%edi, %ymm3
	movl	-80(%rsp), %edi                 # 4-byte Reload
	kmovd	%eax, %k7
	movq	720(%rsp), %rax
	vmovsd	%xmm7, %xmm7, %xmm15 {%k7} {z}
	vpbroadcastd	%r10d, %ymm0
	movq	712(%rsp), %r10
	vmovsd	%xmm7, %xmm7, %xmm7 {%k1} {z}
	vbroadcastsd	%xmm15, %zmm21
	vbroadcastsd	%xmm7, %zmm15
	vxorpd	%xmm7, %xmm7, %xmm7
	vmovupd	%zmm21, 464(%rsp)               # 64-byte Spill
	vpbroadcastd	%edi, %ymm4
	movl	-48(%rsp), %edi                 # 4-byte Reload
	vmovupd	%zmm15, -48(%rsp)               # 64-byte Spill
	vpbroadcastd	%edi, %ymm25
	xorl	%edi, %edi
	.p2align	4
.LBB3_2:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB3_3 Depth 2
	vbroadcastsd	152(%rsi), %zmm8
	movq	$-8, %rbp
	vmovups	%zmm8, 208(%rsp)                # 64-byte Spill
	.p2align	4
.LBB3_3:                                #   Parent Loop BB3_2 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vpaddd	32(%r9,%rbp,4), %ymm6, %ymm2
	vmovupd	64(%rcx,%rbp,8), %zmm15
	kxnorw	%k0, %k0, %k1
	vpmaxsd	%ymm7, %ymm2, %ymm8
	vmovdqu	%ymm2, -80(%rsp)                # 32-byte Spill
	vxorpd	%xmm7, %xmm7, %xmm7
	vpminsd	%ymm9, %ymm8, %ymm26
	vpxor	%xmm8, %xmm8, %xmm8
	vpxor	%xmm9, %xmm9, %xmm9
	vpaddd	.LCPI3_5(%rip){1to8}, %ymm26, %ymm2
	vpsubd	%ymm6, %ymm26, %ymm28
	vgatherdpd	(%rsi,%ymm26,8), %zmm8 {%k1}
	kxnorw	%k0, %k0, %k1
	vmovdqa	%ymm14, %ymm6
	vgatherdpd	(%rsi,%ymm28,8), %zmm9 {%k1}
	vmovupd	%zmm15, 272(%rsp)               # 64-byte Spill
	kxnorw	%k0, %k0, %k1
	vpcmpeqd	%ymm0, %ymm28, %k2
	vsubpd	%zmm8, %zmm9, %zmm10
	vsubpd	%zmm15, %zmm9, %zmm9
	vsubpd	%zmm8, %zmm15, %zmm8
	vxorpd	%xmm15, %xmm15, %xmm15
	vdivpd	%zmm10, %zmm9, %zmm29
	vmulpd	%zmm10, %zmm10, %zmm11
	vdivpd	%zmm10, %zmm8, %zmm17
	vxorpd	%xmm9, %xmm9, %xmm9
	vdivpd	%zmm13, %zmm11, %zmm11
	vxorpd	%xmm13, %xmm13, %xmm13
	vmulpd	%zmm29, %zmm29, %zmm8
	vmulpd	%zmm12, %zmm17, %zmm31
	vxorpd	%xmm12, %xmm12, %xmm12
	vfmsub132pd	%zmm29, %zmm29, %zmm8   # zmm8 = (zmm8 * zmm29) - zmm29
	vblendmpd	%zmm17, %zmm31, %zmm18 {%k2}
	vpcmpeqd	%ymm1, %ymm28, %k2
	vblendmpd	%zmm17, %zmm31, %zmm20 {%k2}
	vpcmpeqd	%ymm14, %ymm28, %k2
	vblendmpd	%zmm17, %zmm31, %zmm16 {%k2}
	vpcmpeqd	%ymm3, %ymm28, %k2
	vmulpd	%zmm8, %zmm11, %zmm27
	vmulpd	%zmm17, %zmm17, %zmm8
	vfmsub132pd	%zmm17, %zmm17, %zmm8   # zmm8 = (zmm8 * zmm17) - zmm17
	vmulpd	%zmm8, %zmm11, %zmm30
	vxorpd	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rdx,%ymm26,8), %zmm8 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm11, %xmm11, %xmm11
	vgatherdpd	(%rdx,%ymm28,8), %zmm9 {%k1}
	vpcmpeqd	%ymm0, %ymm26, %k1
	vmovapd	%zmm22, %zmm10 {%k1} {z}
	kxnorw	%k0, %k0, %k1
	vfmadd231pd	%zmm10, %zmm29, %zmm18  # zmm18 = (zmm29 * zmm10) + zmm18
	vxorpd	%xmm10, %xmm10, %xmm10
	vmulpd	%zmm30, %zmm9, %zmm19
	vfmadd231pd	%zmm8, %zmm27, %zmm19   # zmm19 = (zmm27 * zmm8) + zmm19
	vpaddd	%ymm24, %ymm26, %ymm8
	vmovdqa64	%ymm4, %ymm24
	vgatherdpd	(%rdx,%ymm8,8), %zmm10 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rdx,%ymm2,8), %zmm8 {%k1}
	vpcmpeqd	%ymm1, %ymm26, %k1
	vpaddd	.LCPI3_9(%rip){1to8}, %ymm26, %ymm2
	vmovapd	%zmm22, %zmm9 {%k1} {z}
	vfmadd231pd	%zmm9, %zmm29, %zmm20   # zmm20 = (zmm29 * zmm9) + zmm20
	vpaddd	.LCPI3_7(%rip){1to8}, %ymm26, %ymm9
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm30, %zmm8, %zmm21
	vpaddd	.LCPI3_6(%rip){1to8}, %ymm26, %ymm8
	vfmadd231pd	%zmm10, %zmm27, %zmm21  # zmm21 = (zmm27 * zmm10) + zmm21
	vxorpd	%xmm10, %xmm10, %xmm10
	vgatherdpd	(%rdx,%ymm8,8), %zmm10 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm8, %xmm8, %xmm8
	vgatherdpd	(%rdx,%ymm9,8), %zmm8 {%k1}
	vpcmpeqd	%ymm14, %ymm26, %k1
	vmovdqu	-112(%rsp), %ymm14              # 32-byte Reload
	vmovapd	%zmm22, %zmm9 {%k1} {z}
	vfmadd231pd	%zmm9, %zmm29, %zmm16   # zmm16 = (zmm29 * zmm9) + zmm16
	vpaddd	.LCPI3_8(%rip){1to8}, %ymm26, %ymm9
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm8, %zmm30, %zmm8
	vfmadd231pd	%zmm10, %zmm27, %zmm8   # zmm8 = (zmm27 * zmm10) + zmm8
	vgatherdpd	(%rdx,%ymm9,8), %zmm11 {%k1}
	kxnorw	%k0, %k0, %k1
	vblendmpd	%zmm17, %zmm31, %zmm9 {%k2}
	vpcmpeqd	%ymm4, %ymm28, %k2
	vgatherdpd	(%rdx,%ymm2,8), %zmm12 {%k1}
	vpcmpeqd	%ymm3, %ymm26, %k1
	vpaddd	.LCPI3_10(%rip){1to8}, %ymm26, %ymm2
	vmovapd	%zmm22, %zmm10 {%k1} {z}
	vfmadd231pd	%zmm10, %zmm29, %zmm9   # zmm9 = (zmm29 * zmm10) + zmm9
	kxnorw	%k0, %k0, %k1
	vaddpd	%zmm8, %zmm16, %zmm8
	vmovupd	400(%rsp), %zmm16               # 64-byte Reload
	vmulpd	%zmm12, %zmm30, %zmm10
	vpaddd	.LCPI3_11(%rip){1to8}, %ymm26, %ymm12
	vgatherdpd	(%rdx,%ymm2,8), %zmm13 {%k1}
	kxnorw	%k0, %k0, %k1
	vfmadd231pd	%zmm11, %zmm27, %zmm10  # zmm10 = (zmm27 * zmm11) + zmm10
	vblendmpd	%zmm17, %zmm31, %zmm11 {%k2}
	vpaddd	.LCPI3_12(%rip){1to8}, %ymm26, %ymm2
	vpcmpeqd	%ymm5, %ymm28, %k2
	vaddpd	%zmm10, %zmm9, %zmm9
	vgatherdpd	(%rdx,%ymm12,8), %zmm15 {%k1}
	vpcmpeqd	%ymm4, %ymm26, %k1
	vmovapd	%ymm0, %ymm4
	vxorpd	%xmm0, %xmm0, %xmm0
	vmovapd	%zmm22, %zmm12 {%k1} {z}
	vfmadd231pd	%zmm12, %zmm29, %zmm11  # zmm11 = (zmm29 * zmm12) + zmm11
	kxnorw	%k0, %k0, %k1
	vgatherdpd	(%rdx,%ymm2,8), %zmm7 {%k1}
	kxnorw	%k0, %k0, %k1
	vmovapd	%ymm23, %ymm2
	vxorpd	%xmm23, %xmm23, %xmm23
	vmulpd	%zmm15, %zmm30, %zmm12
	vpaddd	.LCPI3_13(%rip){1to8}, %ymm26, %ymm15
	vfmadd231pd	%zmm13, %zmm27, %zmm12  # zmm12 = (zmm27 * zmm13) + zmm12
	vblendmpd	%zmm17, %zmm31, %zmm13 {%k2}
	vpcmpeqd	%ymm14, %ymm28, %k2
	vaddpd	%zmm12, %zmm11, %zmm10
	vgatherdpd	(%rdx,%ymm15,8), %zmm23 {%k1}
	vpcmpeqd	%ymm5, %ymm26, %k1
	vmovapd	%zmm22, %zmm15 {%k1} {z}
	vfmadd231pd	%zmm15, %zmm29, %zmm13  # zmm13 = (zmm29 * zmm15) + zmm13
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm23, %zmm30, %zmm15
	vpaddd	.LCPI3_15(%rip){1to8}, %ymm26, %ymm23
	vfmadd231pd	%zmm7, %zmm27, %zmm15   # zmm15 = (zmm27 * zmm7) + zmm15
	vpaddd	.LCPI3_14(%rip){1to8}, %ymm26, %ymm7
	vaddpd	%zmm15, %zmm13, %zmm11
	vmovupd	-48(%rsp), %zmm15               # 64-byte Reload
	vgatherdpd	(%rdx,%ymm7,8), %zmm0 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm7, %xmm7, %xmm7
	vgatherdpd	(%rdx,%ymm23,8), %zmm7 {%k1}
	vpcmpeqd	%ymm14, %ymm26, %k1
	vmovdqa	%ymm5, %ymm14
	vmovdqa	%ymm3, %ymm5
	vmovdqa	%ymm1, %ymm3
	vblendmpd	%zmm17, %zmm31, %zmm1 {%k2}
	vpcmpeqd	%ymm25, %ymm26, %k2
	vmovapd	%zmm22, %zmm23 {%k1} {z}
	vfmadd231pd	%zmm23, %zmm29, %zmm1   # zmm1 = (zmm29 * zmm23) + zmm1
	vpbroadcastd	.LCPI3_16(%rip), %ymm23 # ymm23 = [140,140,140,140,140,140,140,140]
	vpcmpeqd	%ymm25, %ymm28, %k1
	vmovapd	%zmm17, %zmm31 {%k1}
	vpaddd	.LCPI3_17(%rip){1to8}, %ymm26, %ymm17
	kxnorw	%k0, %k0, %k1
	vmulpd	%zmm7, %zmm30, %zmm7
	vfmadd231pd	%zmm0, %zmm27, %zmm7    # zmm7 = (zmm27 * zmm0) + zmm7
	vmovapd	%zmm22, %zmm0 {%k2} {z}
	vfmadd231pd	%zmm0, %zmm29, %zmm31   # zmm31 = (zmm29 * zmm0) + zmm31
	vpaddd	%ymm23, %ymm26, %ymm0
	vpxord	%xmm23, %xmm23, %xmm23
	vgatherdpd	(%rdx,%ymm0,8), %zmm23 {%k1}
	kxnorw	%k0, %k0, %k1
	vxorpd	%xmm0, %xmm0, %xmm0
	vgatherdpd	(%rdx,%ymm17,8), %zmm0 {%k1}
	vmovupd	272(%rsp), %zmm17               # 64-byte Reload
	vcmpeqpd	208(%rsp), %zmm17, %k1          # 64-byte Folded Reload
	vaddpd	%zmm7, %zmm1, %zmm1
	vmovupd	64(%r8,%rbp,8), %zmm7
	vaddpd	%zmm19, %zmm18, %zmm17
	vaddpd	%zmm21, %zmm20, %zmm18
	vmovupd	16(%rsp), %zmm19                # 64-byte Reload
	vmovupd	464(%rsp), %zmm21               # 64-byte Reload
	vmovupd	528(%rsp), %zmm20               # 64-byte Reload
	vmulpd	%zmm0, %zmm30, %zmm0
	vfmadd231pd	%zmm23, %zmm27, %zmm0   # zmm0 = (zmm27 * zmm23) + zmm0
	vmovapd	%ymm2, %ymm23
	vpcmpltd	-80(%rsp), %ymm23, %k1 {%k1}    # 32-byte Folded Reload
	vmovupd	336(%rsp), %zmm2                # 64-byte Reload
	vaddpd	%zmm0, %zmm31, %zmm0
	vmovapd	%zmm2, %zmm17 {%k1}
	vmovupd	144(%rsp), %zmm2                # 64-byte Reload
	vmovapd	%zmm16, %zmm18 {%k1}
	vmulpd	%zmm18, %zmm7, %zmm13
	vmovupd	80(%rsp), %zmm18                # 64-byte Reload
	vmulpd	%zmm17, %zmm7, %zmm12
	vmovapd	%zmm19, %zmm10 {%k1}
	vmovapd	%zmm20, %zmm11 {%k1}
	vmovapd	%zmm21, %zmm1 {%k1}
	vmovapd	%zmm15, %zmm0 {%k1}
	vmulpd	%zmm10, %zmm7, %zmm10
	vmulpd	%zmm11, %zmm7, %zmm11
	vmulpd	%zmm1, %zmm7, %zmm1
	vmulpd	%zmm0, %zmm7, %zmm0
	vmovupd	%zmm12, 64(%r13,%rbp,8)
	vmovupd	%zmm13, 64(%r12,%rbp,8)
	vbroadcastsd	.LCPI3_2(%rip), %zmm13  # zmm13 = [6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0,6.0E+0]
	vxorpd	%xmm12, %xmm12, %xmm12
	vmovapd	%zmm2, %zmm8 {%k1}
	vmovapd	%zmm18, %zmm9 {%k1}
	vmulpd	%zmm8, %zmm7, %zmm8
	vmulpd	%zmm9, %zmm7, %zmm9
	vxorpd	%xmm7, %xmm7, %xmm7
	vmovupd	%zmm8, 64(%r15,%rbp,8)
	vmovupd	%zmm9, 64(%r14,%rbp,8)
	vmovupd	%zmm10, 64(%rbx,%rbp,8)
	vmovupd	%zmm11, 64(%r11,%rbp,8)
	vmovupd	%zmm1, 64(%r10,%rbp,8)
	vmovupd	%zmm0, 64(%rax,%rbp,8)
	vmovapd	%ymm4, %ymm0
	vmovdqa64	%ymm24, %ymm4
	vpbroadcastd	.LCPI3_1(%rip), %ymm9   # ymm9 = [18,18,18,18,18,18,18,18]
	vpbroadcastd	.LCPI3_4(%rip), %ymm24  # ymm24 = [20,20,20,20,20,20,20,20]
	vmovdqa	%ymm3, %ymm1
	vmovdqa	%ymm5, %ymm3
	vmovdqa	%ymm14, %ymm5
	vmovdqa	%ymm6, %ymm14
	vpcmpeqd	%ymm6, %ymm6, %ymm6
	addq	$8, %rbp
	cmpq	$56, %rbp
	jb	.LBB3_3
# %bb.4:                                #   in Loop: Header=BB3_2 Depth=1
	addq	$64, %rdi
	addq	$512, %rax                      # imm = 0x200
	addq	$512, %r10                      # imm = 0x200
	addq	$512, %r11                      # imm = 0x200
	addq	$512, %rbx                      # imm = 0x200
	addq	$512, %r14                      # imm = 0x200
	addq	$512, %r15                      # imm = 0x200
	addq	$512, %r12                      # imm = 0x200
	addq	$512, %r13                      # imm = 0x200
	addq	$512, %r8                       # imm = 0x200
	addq	$256, %r9                       # imm = 0x100
	addq	$512, %rcx                      # imm = 0x200
	cmpq	-120(%rsp), %rdi                # 8-byte Folded Reload
	jl	.LBB3_2
.LBB3_5:                                # %._crit_edge
	addq	$600, %rsp                      # imm = 0x258
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end3:
	.size	vdw_spline_theta_b8_plane, .Lfunc_end3-vdw_spline_theta_b8_plane
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
