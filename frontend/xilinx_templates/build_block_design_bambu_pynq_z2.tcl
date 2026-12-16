# This file is part of SNN2Bitstream.
# Copyright (C) 2026 Xindan Zhang, Sorbonne Université, CNRS, LIP6

# SNN2Bitstream is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# SNN2Bitstream is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

# Vivado block design for Bambu HLS on PYNQ-Z2.
# FCLK_CLK0 at 75 MHz: the Bambu RTL does not meet 100 MHz on the xc7z020 (worst path about 12.6 ns).

set root_dir   [file normalize [pwd]]
set script_dir [file normalize [file dirname [info script]]]

if {$argc > 0} {
    set user_proj_name [lindex $argv 0]
} elseif {[info exists ::env(PROJECT_NAME)]} {
    set user_proj_name $::env(PROJECT_NAME)
} else {
    set user_proj_name "bambu_inference"
}

set board_tag  [expr {[info exists ::env(BOARD_TAG)] && $::env(BOARD_TAG) ne "" ? $::env(BOARD_TAG) : "pynqz2"}]
set proj_name  "${user_proj_name}_${board_tag}"
set proj_dir   [file normalize "$root_dir/vivado_${proj_name}"]

set part_name    "xc7z020clg400-1"
set clk_mhz      75
set bd_name      design_1
set ps_name      ps7_0
set wrapper_name bambu_wrapper_0
set gpio_name    axi_gpio_0
set clk          "/$ps_name/FCLK_CLK0 ($clk_mhz MHz)"

puts "===> user_proj_name = $user_proj_name"
puts "===> root_dir       = $root_dir"
puts "===> proj_dir       = $proj_dir"

create_project -force $proj_name $proj_dir -part $part_name

add_files -norecurse [list \
    [file normalize "$root_dir/inference.v"] \
    [file normalize "$root_dir/bambu_inference_axi_wrapper.v"] \
]
update_compile_order -fileset sources_1

create_bd_design $bd_name

source [file normalize "$script_dir/boards/pynq_z2_ps7.tcl"]
set ps_vlnv [lindex [lsort -dictionary [get_ipdefs -all -filter {NAME == processing_system7}]] end]
create_bd_cell -type ip -vlnv $ps_vlnv $ps_name
set_property -dict $ps7_pynq_z2_config [get_bd_cells $ps_name]
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_USE_M_AXI_GP1 {0} CONFIG.PCW_USE_S_AXI_GP0 {0} \
    CONFIG.PCW_USE_S_AXI_HP0 {0} CONFIG.PCW_USE_S_AXI_HP1 {0} CONFIG.PCW_USE_S_AXI_HP2 {0} CONFIG.PCW_USE_S_AXI_HP3 {0} \
    CONFIG.PCW_EN_CLK0_PORT {1} CONFIG.PCW_EN_CLK1_PORT {0} CONFIG.PCW_EN_CLK2_PORT {0} CONFIG.PCW_EN_CLK3_PORT {0} \
    CONFIG.PCW_FCLK0_PERIPHERAL_CLKSRC {DDR PLL} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $clk_mhz \
    CONFIG.PCW_USE_FABRIC_INTERRUPT {0} CONFIG.PCW_IRQ_F2P_INTR {0} \
    CONFIG.PCW_GPIO_EMIO_GPIO_ENABLE {0} CONFIG.PCW_I2C1_PERIPHERAL_ENABLE {0} \
] [get_bd_cells $ps_name]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} \
    [get_bd_cells $ps_name]
set act_mhz [get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ [get_bd_cells $ps_name]]
if {abs($act_mhz - $clk_mhz) > 0.01} {
    puts "\[Error\] FCLK_CLK0 is $act_mhz MHz, expected $clk_mhz MHz"
    exit 1
}

create_bd_cell -type module -reference bambu_inference_axi_wrapper $wrapper_name

set gpio_vlnv [lindex [lsort -dictionary [get_ipdefs -all -filter {NAME == axi_gpio}]] end]
create_bd_cell -type ip -vlnv $gpio_vlnv $gpio_name
set_property -dict [list CONFIG.C_GPIO_WIDTH {4} CONFIG.C_ALL_OUTPUTS {1}] [get_bd_cells $gpio_name]
make_bd_intf_pins_external [get_bd_intf_pins $gpio_name/GPIO]
set_property name leds_4bits [get_bd_intf_ports -of_objects [get_bd_intf_nets -of_objects [get_bd_intf_pins $gpio_name/GPIO]]]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master $clk Clk_slave $clk Clk_xbar $clk \
    Master /$ps_name/M_AXI_GP0 Slave /$gpio_name/S_AXI \
    ddr_seg Auto intc_ip {New AXI Interconnect} master_apm 0 \
] [get_bd_intf_pins $gpio_name/S_AXI]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master $clk Clk_slave $clk Clk_xbar $clk \
    Master /$ps_name/M_AXI_GP0 Slave /$wrapper_name/S_AXI_CONTROL \
    ddr_seg Auto intc_ip /ps7_0_axi_periph master_apm 0 \
] [get_bd_intf_pins $wrapper_name/S_AXI_CONTROL]

assign_bd_address
regenerate_bd_layout

validate_bd_design
save_bd_design

set bd_file [get_files "$proj_dir/$proj_name.srcs/sources_1/bd/$bd_name/$bd_name.bd"]
make_wrapper -files $bd_file -top
set wrapper_file "$proj_dir/$proj_name.srcs/sources_1/bd/$bd_name/hdl/${bd_name}_wrapper.v"
add_files -norecurse $wrapper_file
set_property top ${bd_name}_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse [file normalize "$script_dir/boards/pynq_z2_leds.xdc"]
update_compile_order -fileset sources_1

if {[catch {exec nproc} n_cpu] || ![string is integer -strict $n_cpu]} {
    set n_cpu 8
}
set n_jobs [expr {$n_cpu < 8 ? $n_cpu : 8}]

launch_runs synth_1 -jobs $n_jobs
wait_on_run synth_1

launch_runs impl_1 -to_step write_bitstream -jobs $n_jobs
wait_on_run impl_1

set xsa_file "$proj_dir/${user_proj_name}_${board_tag}.xsa"
write_hw_platform -fixed -force -include_bit -file $xsa_file

puts "===> Vivado build completed."
puts "     Project directory: $proj_dir"
puts "     Bitstream:         $proj_dir/$proj_name.runs/impl_1/${bd_name}_wrapper.bit"
puts "     XSA:               $xsa_file"

exit
