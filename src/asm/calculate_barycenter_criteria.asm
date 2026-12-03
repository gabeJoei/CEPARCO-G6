section .data
align 32
; Mask for loading 5 elements ONLY
mask5: dd -1, -1, -1, -1, -1, 0, 0, 0

section .text
global calculate_barycenter_criteria
default rel

calculate_barycenter_criteria:
    ; PARAMETERS: float *class1, float *classNeg1, float *X,  float *filtered, size_t numFeatures, size_t rows
    ; ASSIGNEMNT: class1 (RCX), classNeg1 (RDX), *X (R8), *filtered (R9) , numFeatures (rbp + 48), rows (rbp + 56)

    push rbp ; create stack frame as callee
    mov rbp, rsp

    mov rax, rcx ; class1
    mov rax, rdx ; classNeg1
    mov rax, r8 ; *X
    mov rax, r9 ; *filtered
    mov rax, [rbp + 48] ; numFeatures
    mov rax, [rbp + 56] ; numRows

    ; make sure rows is not 0
    cmp qword [rbp + 56], 0
    jz .break
    
    xor r11, r11   
    xor r13, r13     ; clear register r11 to be used for row index.

    ;Set ymm4 to ymm7 into 0
    vpxor ymm7, ymm7, ymm7   
    vpxor ymm6, ymm6, ymm6    
    vpxor ymm5, ymm5, ymm5
    vpxor ymm4, ymm4, ymm4

    ; RECALL: YMM takes in 8 floats so we have 0 extra floats that we dont want
    vmovdqa ymm8, [mask5]   ; we create 5 element mask into ymm1 so we can mask the 8 elements later on
    
    ; rows = RDX is the vector size. 
    ; RECALL: indexing in C is X[row * NUM_FEATURES + col]



.loop_rows:
    ; move to computing mean if all features in each datapoint has been added
    cmp r11, [rbp + 56] ; this checks if the current row equals the total size 
    jae .break ; its jumps if greater than and equals

    ; calculate indexing offset X[row * NUM_FEATURES] since we only need datapoints
    mov r12, r11
    imul r12, qword[rbp + 48]      ; rax = r11 * rcx (row * NUM_FEATURES)
    mov rax, r12

    ; load ONLY 5 floats x1..x5 of current row 

    ;load the current row of the dataset (5 features) : *X
    vmaskmovps ymm0, ymm8, [r8 + rax * 4] 
  
    ;Class1, the calculated centroid for class1
    vmaskmovps ymm1, ymm8, [rcx] 
    ;classNeg1, the calculated centroid for classNeg1
    vmaskmovps ymm2, ymm8, [rdx] 

    ; if it match, then 1 and if it does not match 0
    vcmpps ymm3,ymm1,ymm2,0
    vmovmskps eax, ymm3
    ; compares if everything is equal, thus making it 11111111 == 255
    cmp eax, 255
    je .break; checks if equals.
    
    ; Subtract the value of ymm0 to ymm1 vertically
    vsubps ymm6, ymm0, ymm1 ; || x - Zbj || = A 
    vsubps ymm5, ymm1, ymm2 ; || Zbi -  Zbj || = B 

    ; Raise ymm6 and ymm5 by 2 or multiple ymm6 and ymm5 by itself, squaring the diff
    vmulps ymm6, ymm6, ymm6 ; A * A
    vmulps ymm5, ymm5, ymm5 ; B * B
    
    ; Separately add elements 1-4 and 5th element because 
    ; vhaddps can only add 128 bits instead of 256 bits

    ;Splits the xmm6 into two 128 bits then stores the upper half into xmm7
    vextractf128 xmm7, ymm6, 1
    vaddps xmm6, xmm6, xmm7 ; adds the two 128 bits together, vertically
    vhaddps xmm6, xmm6, xmm6 ; conducts a horizontal add, where elem 1 and elem 2 are added and elem 3 and elem 4
    vhaddps xmm6, xmm6, xmm6 ; Performs the last horizontal add, of the two summation.
    
  
    vextractf128 xmm7, ymm5, 1
    vaddps xmm5, xmm5, xmm7
    vhaddps xmm5, xmm5, xmm5
    vhaddps xmm5, xmm5, xmm5 ; Summation of B element 
    
    ; Store the sqrt value of ymm6 and ymm5 to r6 and r7 register
    vsqrtss xmm6, xmm6, xmm6 ; Sqrt of A, the sqrt of xmm6
    vsqrtss xmm5, xmm5, xmm5 ; Sqrt of B, the sqrt of xmm5

    ; Main comparision, if the euclidean distance of r6 is greater than
    ; the euclidean distance of r5 then store the value else, move to the next row
    
    comiss xmm6, xmm5
    jb .store

    inc r11 ; move to next rows
    jmp .loop_rows

.store:
    mov r10, r13
    imul r10, 5

    vmaskmovps [r9 + r10 * 4], ymm8, ymm0
 
    inc r11 ; move to next rows
    inc r13
    jmp .loop_rows

.break:
    mov rax, r13
    pop rbp
    ret